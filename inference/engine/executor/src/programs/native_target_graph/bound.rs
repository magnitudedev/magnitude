use super::{
    block::{PassGraph, PreparedTargetBlockGraph},
    classes::{BindingKey, Passes, StagedClass, binding_key, block_class, once_class},
    entry::{EntryTokens, PreparedPerLayerEntryGraph, PreparedTargetEntryGraph},
    heap::{GraphCounts, block_binding_storage},
    prepared::{PreparedTargetGraphs, block_scope},
    weights::{BankPort, GraphPark, GraphTimeline},
};
use crate::{
    AllocationError, ResidentTarget,
    device_table::ResidentTable,
    operators::routed::split::{
        Crossing, Extents, OnceStage, RunStage, SplitValues, Stage,
    },
    programs::native_constants::ConstantTensors,
    stored_table::{SelectionNotice, StoredTable},
    streamed_table::StreamedTable,
};
use magnitude_family_contracts::{WeightRole, WeightScope};
use seismic::{BoundNativeGraphPlan, HostHeap, NativePort};
use std::{cell::RefCell, collections::BTreeMap, sync::Arc};

pub(crate) struct BoundTargetGraphs {
    /// The prepared graphs these bind: the load's one copy, shared with
    /// its attested programs. They are immutable once sealed.
    pub prepared: Arc<PreparedTargetGraphs>,
    pub entry_bound: BTreeMap<(u64, EntryTokens), BoundNativeGraphPlan>,
    /// Per block, its bound graphs (`BlockBindings`).
    pub(super) bound: Vec<BlockBindings>,
    pub(super) constants: Vec<seismic::Tensor>,
    pub per_layer: Option<BoundPerLayerEntry>,
    /// Split-layer shapes of a load with split layers; their crossing and
    /// merged pass buffers (`merged.experts`, `merged.table`) are allocated
    /// elastically in `held` (`hold_group`) and freed on transition to decode.
    pub(super) split_layers: Option<super::SplitLayers>,
    /// The floor group's buffers, of one place (decode): never released.
    pub(super) floor: Arc<GroupBuffers>,
    /// The buffers of the group of more places held now, if any: kept while
    /// memory is Normal, released at Reclaim's surplus rung.
    pub(super) held: RefCell<Option<Arc<GroupBuffers>>>,
    /// Workspace bytes already covered by every target slot's shared startup
    /// arena (`AllocatedResources::arena`), or `0` when the target family's
    /// decode floor workspace is `0`.
    pub(super) covered_workspace_bytes: u64,
    /// Unified elastic workspace arena for all prefill graphs (`rows > VERIFY_ROWS`,
    /// `Fill`, and `Pass`) whose workspace exceeds `covered_workspace_bytes`.
    /// Held for the duration of a prompt group (`hold_group`) and
    /// released with `IdleClass` (`take_group`) so decode reclaims 100% of
    /// prefill workspace for the expert bank.
    pub(super) prefill_arena: RefCell<Option<Arc<seismic::NativeGraphArena>>>,
    /// The token embedding as the entries gather it.
    pub embedding: ResidentTable,
    /// The stored tables the blocks read (`stored_table_rows`), by block.
    pub stored: BTreeMap<usize, Arc<StoredTable>>,
    /// Where steps reading selected tokens copy them for the host: present
    /// with a stored table (`EntryNotice`).
    pub notice: Option<SelectionNotice>,
    /// The expert bank of a load that streams its routed experts: every
    /// step is one of its steps.
    pub bank: Option<Arc<crate::experts::ExpertBank>>,
    /// Bound `ResidualForm::BlockAttention` executor when the target uses
    /// Block Attention Residuals (Inkling 2); `None` for standard sealed graphs.
    pub(crate) block_attn_res: Option<Arc<super::block_attn_res::BoundBlockAttnRes>>,
}

/// A run of a step of its load's expert bank: the bank, the step's
/// sequence in it (`ExpertStep::sequence`), whether the step times its
/// blocks (`ExpertStep::samples`), and how its chain is served
/// (`ChainServing`), so each whole decode block takes its resident form
/// (`PreparedTargetGraphs::run_stage`) and each whole prompt block skips
/// scratch fills. Only a load with a bank holds graphs of bank parts and parks
/// (`PreparedTargetGraphs::bind_weights`).
#[derive(Clone)]
pub(crate) struct BankRun {
    pub(crate) bank: Arc<crate::experts::ExpertBank>,
    pub(crate) sequence: u64,
    /// The step's front rows (STEP_FRONT's bits), its step words carry.
    pub(crate) front: u32,
    /// The step's active (non-padding) rows (STEP_ROWS), its step words carry.
    pub(crate) actual_rows: u32,
    pub(crate) sampled: bool,
    pub(crate) serving: crate::experts::ChainServing,
}

impl BankRun {
    /// Whether block `index`'s streamed layer runs its resident decode form
    /// (`RunStage::Resident`) in this chain.
    pub(crate) fn block_decode_resident(&self, index: usize) -> bool {
        let Some(layer) = self.bank.plan().block_layer(index) else {
            return false;
        };
        self.serving.decode_resident(layer, self.bank.plan().sets_step(layer))
    }

    /// Whether block `index`'s streamed layer is whole (`POLICY_WHOLE == 1`)
    /// in this chain, so a prompt group skips `routed_scratch_request` and
    /// `run_fill` on it.
    pub(crate) fn block_whole(&self, index: usize) -> bool {
        let Some(layer) = self.bank.plan().block_layer(index) else {
            return false;
        };
        self.serving.layer_whole(layer)
    }

    /// Prepare one unified zero-switch 3-tier streamed decode flight for block
    /// `index` over `rows` rows: acquires the next ring slot lock-free via
    /// `completed_gen`, populates the host-mapped `ready_slot` descriptor
    /// header, notifies `DecodeReactor`, and returns the bound tensors and
    /// timeline handles (`land_gate`, `completed_gen`, `gen`).
    pub(crate) fn prepare_unified_decode_flight(
        &self,
        index: usize,
        rows: u64,
        mask_hits_back: bool,
        direct_tier: bool,
    ) -> Result<crate::experts::UnifiedDecodeFlight, String> {
        let layer = self
            .bank
            .plan()
            .block_layer(index)
            .ok_or_else(|| format!("target block {index} has no streamed routed layer"))?;
        self.bank
            .prepare_unified_decode_flight(layer, self.sequence, rows, mask_hits_back, direct_tier)
    }

    /// If prefill copies host-tier experts into VRAM scratch via hardware DMA
    /// (`ExpertBank::tier_copy_dma`), returns the streamed layer index for
    /// block `index`; otherwise `None`.
    pub(crate) fn tier_copy_dma_layer(&self, index: usize) -> Result<Option<usize>, String> {
        if !self.bank.tier_copy_dma() {
            return Ok(None);
        }
        self.bank.plan().block_layer(index).ok_or_else(|| format!("target block {index} has no streamed routed layer")).map(Some)
    }

    /// Bind `graph`'s bank parts for this run as block `index` at chain
    /// place `place` (`placed_banks`), and its park and publication nodes
    /// to the bank's park timeline (`crate::experts::Parks`); the run takes
    /// their values when queued ([`Self::register_parks`]). The parts bind
    /// through `charges` (`seismic::NativeGraphBindings::set`).
    pub(crate) fn bind<P>(
        &self,
        graph: &PreparedTargetBlockGraph<P>,
        index: usize,
        place: usize,
        charges: &seismic::Charges,
        bindings: &mut seismic::NativeGraphBindings,
    ) -> Result<(), String> {
        for (port, words) in placed_banks(&self.bank, graph, index, place)? {
            bindings.set(charges, port, &words).map_err(|error| error.to_string())?;
        }
        for &(_, port) in &graph.parks {
            bindings.set_park(port, self.bank.parks().timeline()).map_err(|error| error.to_string())?;
        }
        Ok(())
    }

    pub(crate) fn bind_window<P>(
        &self,
        graph: &PreparedTargetBlockGraph<P>,
        index: usize,
        window: u64,
        charges: &seismic::Charges,
        bindings: &mut seismic::NativeGraphBindings,
    ) -> Result<(), String> {
        for (port, words) in windowed_banks(&self.bank, graph, index, window)? {
            bindings.set(charges, port, &words).map_err(|error| error.to_string())?;
        }
        Ok(())
    }

    /// Whether `graph`'s run in this step is sampled for its block's
    /// device time: a graph whose ends are marked
    /// (`PreparedTargetBlockGraph::span`), of a sampled step.
    pub(crate) fn samples<P>(&self, graph: &PreparedTargetBlockGraph<P>) -> bool {
        self.sampled && graph.span.is_some()
    }

    /// `graph`'s run as block `index` of this step was sampled (`spans`):
    /// its streamed layer's block line observes its device time once the
    /// step completes.
    pub(crate) fn block_sampled<P>(&self, graph: &PreparedTargetBlockGraph<P>, index: usize, spans: seismic::NativeSpans) -> Result<(), String> {
        // Only a graph whose ends are marked is sampled (`Self::samples`).
        let marks = graph.span.expect("a sampled run's graph is marked at its ends");
        self.bank.block_sampled(self.sequence, self.bank.plan().block_layer(index).ok_or_else(|| format!("target block {index} has no streamed routed layer"))?, spans, marks);
        Ok(())
    }

    /// This step's fill, `graph`'s run as block `index`, is `followed`
    /// directly by a sibling fill on its queue
    /// (`ExpertBank::fill_followed`), at block `index`'s streamed layer.
    pub(crate) fn fill_followed(&self, index: usize, window: u64, followed: bool) -> Result<(), String> {
        self.bank.fill_followed(self.sequence, self.bank.plan().block_layer(index).ok_or_else(|| format!("target block {index} has no streamed routed layer"))?, window, followed);
        Ok(())
    }

    /// Queue the parks and publications of `graph`'s run as block `index` of
    /// this step that took a value when it was queued (`outputs`, its outputs),
    /// each at block `index`'s streamed layer (`block_scope`), into `queued`
    /// so they activate only when the sequence submits and unwind automatically
    /// if submission is refused.
    pub(crate) fn register_parks<P>(
        &self,
        graph: &PreparedTargetBlockGraph<P>,
        index: usize,
        outputs: &seismic::NativeGraphOutputs,
        queued: &mut crate::experts::QueuedParks,
    ) -> Result<(), String> {
        self.register_parks_for(graph, index, None, outputs, queued)
    }

    pub(crate) fn register_fill_parks<P>(
        &self,
        graph: &PreparedTargetBlockGraph<P>,
        index: usize,
        window: u64,
        outputs: &seismic::NativeGraphOutputs,
        queued: &mut crate::experts::QueuedParks,
    ) -> Result<(), String> {
        self.register_parks_for(graph, index, Some(window), outputs, queued)
    }

    fn register_parks_for<P>(
        &self,
        graph: &PreparedTargetBlockGraph<P>,
        index: usize,
        window: Option<u64>,
        outputs: &seismic::NativeGraphOutputs,
        queued: &mut crate::experts::QueuedParks,
    ) -> Result<(), String> {
        let layer = |scope: WeightScope| self.bank.streamed_layer(block_scope(scope, index)?);
        for &(node, port) in &graph.parks {
            let Some(value) = outputs.park(port) else {
                continue;
            };
            match node {
                GraphTimeline::Park(GraphPark { scope, kind }) => {
                    let kind = match (window, kind) {
                        (Some(w), crate::experts::ParkKind::Round(round)) => {
                            crate::experts::ParkKind::Round(w * self.bank.plan().window_rounds() + round)
                        }
                        (_, kind) => kind,
                    };
                    let site = crate::experts::ParkSite { layer: layer(scope)?, kind };
                    queued.register(self.bank.parks_arc(), value, self.sequence, site);
                }
                GraphTimeline::Publish(scope) => {
                    queued.publish(self.bank.parks_arc(), value, layer(scope)?, self.sequence);
                }
            }
        }
        Ok(())
    }
}

/// The words of `bank` a run of block `index` at chain place `place` binds
/// to `graph`'s placed bank ports (`BankPart::placed`).
pub(crate) fn placed_banks<'g, P>(
    bank: &crate::experts::ExpertBank,
    graph: &'g PreparedTargetBlockGraph<P>,
    index: usize,
    place: usize,
) -> Result<Vec<(&'g NativePort, seismic::Tensor)>, String> {
    graph
        .banks
        .iter()
        .filter(|(bank, _)| bank.part.placed())
        .map(|(port, native)| {
            let scope = block_scope(port.scope, index)?;
            Ok((native, bank.placed(scope, port.part, place)?))
        })
        .collect()
}

pub(crate) fn windowed_banks<'g, P>(
    bank: &crate::experts::ExpertBank,
    graph: &'g PreparedTargetBlockGraph<P>,
    index: usize,
    window: u64,
) -> Result<Vec<(&'g NativePort, seismic::Tensor)>, String> {
    graph
        .banks
        .iter()
        .filter(|(bank, _)| bank.part.windowed())
        .map(|(port, native)| {
            let scope = block_scope(port.scope, index)?;
            Ok((native, bank.windowed(scope, port.part, window)?))
        })
        .collect()
}

pub(super) fn zeros(charges: &seismic::Charges, (element, extents): &Extents) -> Result<seismic::Tensor, AllocationError> {
    seismic::Tensor::zeros(charges, *element, extents).map_err(AllocationError::Tensor)
}

/// Compute the maximum number of whole places that fit inside a single
/// allocation bounded by `max_allocation_bytes`.
///
/// - Returns `places` when the full buffer fits in a single allocation (zero
///   overhead, `chunks.len() == 1`).
/// - When chunking is needed and `align_to_pass` is `Some(p)` with `p > 1`
///   and `max_fit >= p`, rounds `places_per_chunk` down to a multiple of `p`
///   so full merge-set passes align cleanly with chunk boundaries.
/// - Returns `AllocationCapacity` if even a single place exceeds
///   `max_allocation_bytes`.
pub(crate) fn chunk_places_for_limit(
    places: usize,
    place_bytes: u64,
    max_allocation_bytes: u64,
    align_to_pass: Option<usize>,
) -> Result<usize, AllocationError> {
    if places == 0 || place_bytes == 0 {
        return Ok(places.max(1));
    }
    if place_bytes > max_allocation_bytes {
        return Err(AllocationError::Tensor(seismic::TensorError::Execution(
            seismic::ExecutionError::AllocationCapacity {
                required: place_bytes.into(),
                available: max_allocation_bytes,
            },
        )));
    }
    let max_fit = usize::try_from(max_allocation_bytes / place_bytes)
        .unwrap_or(usize::MAX)
        .max(1);
    if max_fit >= places {
        return Ok(places);
    }
    if let Some(pass) = align_to_pass {
        if pass > 1 && max_fit >= pass {
            return Ok((max_fit / pass) * pass);
        }
    }
    Ok(max_fit)
}

/// Logical `[places * region_rows, ...tail]` buffer backed by one or more
/// contiguous `seismic::Tensor` allocations, each bounded by
/// `max_allocation_bytes` (e.g. Vulkan `maxMemoryAllocationSize` = 4 GiB - 4
/// on Linux RADV or 2 GiB on Windows AMD).
///
/// Every individual place slice (and every merge set within
/// `places_per_chunk`) lies contiguously inside a single backing allocation,
/// and starts at a `BUFFER_ALIGNMENT` (256B)-aligned offset whenever
/// `place_bytes` is a multiple of `BUFFER_ALIGNMENT`.
#[derive(Clone)]
pub(crate) struct ChunkedRowBuffer {
    chunks: Vec<seismic::Tensor>,
    places: usize,
    places_per_chunk: usize,
    region_rows: u64,
    tail_extents: Vec<u64>,
}

impl ChunkedRowBuffer {
    /// Allocate a chunked zeroed `[places * region_rows, ...extents[1..]]`
    /// buffer bounded by `max_allocation_bytes`.
    pub(crate) fn zeros(
        charges: &seismic::Charges,
        (element, extents): &Extents,
        places: usize,
        region_rows: u64,
        max_allocation_bytes: u64,
    ) -> Result<Self, AllocationError> {
        let tail = extents[1..].to_vec();
        let place_extents = Self::place_extents(region_rows, &tail);
        let place_bytes = element
            .canonical_byte_len(&place_extents)
            .map_err(|error| AllocationError::Plan(crate::InvariantError {
                context: "chunked group buffer",
                detail: error.to_string(),
            }))?;
        let places_per_chunk = chunk_places_for_limit(places, place_bytes, max_allocation_bytes, None)?;
        Self::allocate_shaped(places, places_per_chunk, region_rows, tail, |chunk_extents| {
            seismic::Tensor::zeros(charges, *element, chunk_extents).map_err(AllocationError::Tensor)
        })
    }

    /// Allocate a chunked host-visible shared `[places * region_rows, ...extents[1..]]`
    /// buffer using an explicit `places_per_chunk` (shared across split buffers).
    pub(crate) fn shared_with_chunk_places(
        charges: &seismic::Charges,
        (element, extents): &Extents,
        places: usize,
        places_per_chunk: usize,
        region_rows: u64,
    ) -> Result<Self, AllocationError> {
        let tail = extents[1..].to_vec();
        Self::allocate_shaped(places, places_per_chunk, region_rows, tail, |chunk_extents| {
            seismic::Tensor::shared(charges, *element, chunk_extents).map_err(AllocationError::Tensor)
        })
    }

    /// Allocate a flat 1-D chunked zeroed buffer holding `place_elements`
    /// elements per place (for `SplitValues::widest` backing), using an
    /// explicit `places_per_chunk` shared across all split crossing/inverse
    /// buffers.
    fn zeros_flat(
        charges: &seismic::Charges,
        element: seismic::Element,
        place_elements: u64,
        places: usize,
        places_per_chunk: usize,
        region_rows: u64,
    ) -> Result<Self, AllocationError> {
        let places_per_chunk = places_per_chunk.max(1).min(places.max(1));
        let mut chunks = Vec::with_capacity(places.div_ceil(places_per_chunk));
        let mut remaining = places;
        while remaining > 0 {
            let count = remaining.min(places_per_chunk);
            let len = (count as u64).checked_mul(place_elements).ok_or_else(|| {
                AllocationError::Plan(crate::InvariantError {
                    context: "chunked split buffer",
                    detail: "chunk element count overflows".to_owned(),
                })
            })?;
            chunks.push(
                seismic::Tensor::zeros(charges, element, &[len]).map_err(AllocationError::Tensor)?,
            );
            remaining -= count;
        }
        Ok(Self {
            chunks,
            places,
            places_per_chunk,
            region_rows,
            tail_extents: Vec::new(),
        })
    }

    fn allocate_shaped(
        places: usize,
        places_per_chunk: usize,
        region_rows: u64,
        tail_extents: Vec<u64>,
        mut make: impl FnMut(&[u64]) -> Result<seismic::Tensor, AllocationError>,
    ) -> Result<Self, AllocationError> {
        let places_per_chunk = places_per_chunk.max(1).min(places.max(1));
        let mut chunks = Vec::with_capacity(places.div_ceil(places_per_chunk));
        let mut remaining = places;
        while remaining > 0 {
            let count = remaining.min(places_per_chunk);
            let chunk_rows = (count as u64).checked_mul(region_rows).ok_or_else(|| {
                AllocationError::Plan(crate::InvariantError {
                    context: "chunked group buffer",
                    detail: "chunk row count overflows".to_owned(),
                })
            })?;
            let mut extents = Vec::with_capacity(1 + tail_extents.len());
            extents.push(chunk_rows);
            extents.extend_from_slice(&tail_extents);
            chunks.push(make(&extents)?);
            remaining -= count;
        }
        Ok(Self {
            chunks,
            places,
            places_per_chunk,
            region_rows,
            tail_extents,
        })
    }

    fn place_extents(region_rows: u64, tail: &[u64]) -> Vec<u64> {
        let mut extents = Vec::with_capacity(1 + tail.len());
        extents.push(region_rows);
        extents.extend_from_slice(tail);
        extents
    }

    /// Create a layer-shaped view of this flat 1-D widest split buffer,
    /// preserving exact chunk partitioning so every chunk `c` has extents
    /// `[chunk_places * region_rows, ...layer_extents[1..]]`.
    fn view_layer(&self, (_, layer_extents): &Extents) -> Result<Self, String> {
        let tail = layer_extents[1..].to_vec();
        let tail_product = tail.iter().copied().try_fold(1u64, u64::checked_mul).ok_or_else(|| {
            "a layer's view of a split buffer: tail extents overflow".to_owned()
        })?;
        let mut views = Vec::with_capacity(self.chunks.len());
        let mut remaining = self.places;
        for chunk in &self.chunks {
            let count = remaining.min(self.places_per_chunk);
            let chunk_rows = (count as u64)
                .checked_mul(self.region_rows)
                .ok_or_else(|| "a layer's view of a split buffer: rows overflow".to_owned())?;
            let elems = chunk_rows
                .checked_mul(tail_product)
                .ok_or_else(|| "a layer's view of a split buffer: element count overflows".to_owned())?;
            let mut extents = Vec::with_capacity(1 + tail.len());
            extents.push(chunk_rows);
            extents.extend_from_slice(&tail);
            let view = chunk
                .slice_leading(0, elems)
                .and_then(|leading| leading.reshape(&extents))
                .map_err(|error| format!("a layer's view of a split buffer: {error}"))?;
            views.push(view);
            remaining -= count;
        }
        Ok(Self {
            chunks: views,
            places: self.places,
            places_per_chunk: self.places_per_chunk,
            region_rows: self.region_rows,
            tail_extents: tail,
        })
    }

    /// The contiguous leading `rows` of place `place`, guaranteed to lie within
    /// a single backing allocation.
    pub(crate) fn place_rows(&self, place: usize, rows: u64) -> Result<seismic::Tensor, String> {
        if place >= self.places {
            return Err(format!("place {place} exceeds chunked buffer places {}", self.places));
        }
        if rows > self.region_rows {
            return Err(format!("rows {rows} exceed chunked buffer region rows {}", self.region_rows));
        }
        let chunk_idx = place / self.places_per_chunk;
        let local_place = place % self.places_per_chunk;
        let local_start = (local_place as u64) * self.region_rows;
        self.chunks[chunk_idx]
            .slice_leading(local_start, local_start + rows)
            .map_err(|error| error.to_string())
    }

    /// Slice `[local_start..local_end)` from the chunk containing `place`.
    pub(crate) fn chunk_slice(&self, place: usize, local_start: u64, local_end: u64) -> Result<seismic::Tensor, String> {
        let (_, _, chunk) = self.chunk_for_place(place)?;
        chunk
            .slice_leading(local_start, local_end)
            .map_err(|error| error.to_string())
    }

    /// Return `(chunk_start_place, chunk_places, &chunk_tensor)` for the chunk
    /// containing `place`.
    pub(crate) fn chunk_for_place(&self, place: usize) -> Result<(usize, usize, &seismic::Tensor), String> {
        if place >= self.places {
            return Err(format!("place {place} exceeds chunked buffer places {}", self.places));
        }
        let chunk_idx = place / self.places_per_chunk;
        let chunk_start_place = chunk_idx * self.places_per_chunk;
        let chunk_places = (self.places - chunk_start_place).min(self.places_per_chunk);
        Ok((chunk_start_place, chunk_places, &self.chunks[chunk_idx]))
    }

    /// Slice `[start..end)` from a single-chunk (floor/alone) buffer.
    pub(crate) fn slice_single_chunk(&self, start: u64, end: u64) -> Result<seismic::Tensor, seismic::TensorError> {
        debug_assert_eq!(self.chunks.len(), 1, "single-chunk slice requires a 1-chunk buffer");
        self.chunks[0].slice_leading(start, end)
    }

    pub(crate) fn total_rows(&self) -> u64 {
        (self.places as u64) * self.region_rows
    }

    pub(crate) fn region_rows(&self) -> u64 {
        self.region_rows
    }

    pub(crate) fn places_per_chunk(&self) -> usize {
        self.places_per_chunk
    }

    pub(crate) fn tail_extents(&self) -> &[u64] {
        &self.tail_extents
    }

    pub(crate) fn chunks(&self) -> &[seismic::Tensor] {
        &self.chunks
    }
}

/// Chunked split-layer buffers owned by a [`GroupBuffers`]: multi-place
/// `crossing` and `inverse` tensors are [`ChunkedRowBuffer`]s bounded by
/// `max_allocation_bytes`, while single-pass `experts` and `table` remain
/// single contiguous [`seismic::Tensor`] allocations.
pub(crate) struct ChunkedSplitValues {
    pub crossing: Crossing<ChunkedRowBuffer>,
    pub experts: seismic::Tensor,
    pub inverse: ChunkedRowBuffer,
    pub table: seismic::Tensor,
}

impl ChunkedSplitValues {
    fn view(&self, layer: &SplitValues<Extents>) -> Result<Self, String> {
        let view_single = |buffer: &seismic::Tensor, (_, extents): &Extents| {
            buffer
                .slice_leading(0, extents.iter().product())
                .and_then(|leading| leading.reshape(extents))
                .map_err(|error| format!("a layer's view of a split buffer: {error}"))
        };
        let optional = |buffer: &Option<ChunkedRowBuffer>, value: &Option<Extents>| {
            value
                .as_ref()
                .map(|value| {
                    buffer
                        .as_ref()
                        .ok_or_else(|| "a layer's split value has no buffer".to_owned())?
                        .view_layer(value)
                })
                .transpose()
        };
        Ok(Self {
            crossing: Crossing {
                routes: self.crossing.routes.view_layer(&layer.crossing.routes)?,
                weights: self.crossing.weights.view_layer(&layer.crossing.weights)?,
                normalized: self.crossing.normalized.view_layer(&layer.crossing.normalized)?,
                coefficient: optional(&self.crossing.coefficient, &layer.crossing.coefficient)?,
                shared_normalized: layer.crossing.shared_normalized,
                join: optional(&self.crossing.join, &layer.crossing.join)?,
                pre: optional(&self.crossing.pre, &layer.crossing.pre)?,
            },
            experts: view_single(&self.experts, &layer.merged.experts)?,
            inverse: self.inverse.view_layer(&layer.merged.inverse)?,
            table: view_single(&self.table, &layer.merged.table)?,
        })
    }

    fn storage(&self) -> impl Iterator<Item = &seismic::Tensor> {
        self.crossing
            .iter()
            .flat_map(|buf| buf.chunks().iter())
            .chain(self.inverse.chunks().iter())
            .chain([&self.experts, &self.table])
    }
}

/// One double-buffered slot of per-block host-visible `[rows, K]` `i32` route
/// chunked buffers (`Tensor::shared`) for grouped-prefill per-row route export.
struct PromptRoutesSlot {
    in_use: Arc<std::sync::atomic::AtomicBool>,
    blocks: Vec<Option<ChunkedRowBuffer>>,
}

/// Exclusive lease on one [`PromptRoutesSlot`]: guarantees no pipelined chain
/// overwrites the host-visible route buffers while the GPU writes them or
/// while [`TargetOutput::complete`] reads them on the host.
pub(crate) struct PromptRoutesLease {
    in_use: Arc<std::sync::atomic::AtomicBool>,
    blocks: Vec<Option<ChunkedRowBuffer>>,
}

impl PromptRoutesLease {
    /// Host-visible `[rows, K]` `i32` route buffer for block `index`, if
    /// `index` is a streamed split routed block.
    pub(crate) fn routes(&self, index: usize) -> Option<&ChunkedRowBuffer> {
        self.blocks.get(index).and_then(Option::as_ref)
    }

    /// Iterate `(block_index, buffer)` over all captured streamed blocks.
    pub(crate) fn iter_blocks(&self) -> impl Iterator<Item = (usize, &ChunkedRowBuffer)> {
        self.blocks
            .iter()
            .enumerate()
            .filter_map(|(index, buf)| buf.as_ref().map(|buf| (index, buf)))
    }
}

impl Drop for PromptRoutesLease {
    fn drop(&mut self) {
        self.in_use.store(false, std::sync::atomic::Ordering::Release);
    }
}

/// The buffers a prompt group of `places` places holds (`GroupExtents`),
/// with each routed block's views of its crossing and merged positions and
/// of the pass's merged experts and row table (`ChunkedSplitValues::view`),
/// which its stages bind. A launch alone takes the floor's, of one place; a
/// chain the held group's (`BoundTargetGraphs::group`). Multi-place row
/// buffers are chunked by `device.limits().max_allocation` via
/// [`ChunkedRowBuffer`] so oversized groups split cleanly across compliant
/// allocations while keeping every place slice contiguous.
pub(crate) struct GroupBuffers {
    places: usize,
    region_rows: u64,
    split_chunk_places: usize,
    /// The draft input rows of a tapped target: tapped blocks write their
    /// column blocks of the leading rows of a step's region, and the
    /// readout fuses them.
    pub taps: Option<ChunkedRowBuffer>,
    /// The per-layer rows of a per-layer model: the entry writes the leading
    /// rows of a step's region, and every per-layer input sublayer reads
    /// them.
    pub per_layer_rows: Option<ChunkedRowBuffer>,
    /// The step's token rows of a model whose blocks read them: a step of
    /// host tokens copies them into its region in its entry
    /// (`kept_tokens`), and its blocks read them; a step of selected tokens
    /// reads its selection.
    pub token_rows: Option<ChunkedRowBuffer>,
    /// The host's guesses kept for a step of host tokens, of a load that
    /// fronts: `[rows, 2]` (guess, kind) rows its front rows run on, which
    /// its entry copies into its region as it keeps its tokens
    /// (`PreparedTargetEntryGraph::kept_guesses`) and its step words read.
    pub kept_guesses: Option<ChunkedRowBuffer>,
    /// The group's crossing and merged positions beside the load's pass
    /// buffers, of a load whose blocks split.
    split: Option<ChunkedSplitValues>,
    blocks: Vec<Option<ChunkedSplitValues>>,
    /// Double-buffered host-visible per-layer `[rows, K]` `i32` route buffers
    /// (`Tensor::shared`) for grouped-prefill per-row route export into
    /// `TokenRoutes` (empty when no block streams).
    prompt_routes: Vec<PromptRoutesSlot>,
    /// Per place, the two operand carries its run alternates between, of a
    /// load whose decode graphs carry (`GroupExtents::operand_carry`):
    /// a block's graph reads the one the block before wrote and writes the
    /// other, which the next block's reads. A place's graphs run in queue
    /// order, so a carry is rewritten only after its reader.
    operands: Vec<[[seismic::Tensor; 2]; 2]>,
    /// Shared VRAM picks tables (`[places * region_rows, max_top]`, I32),
    /// one per non-overlapping live-interval slot.
    picks_slots: Vec<ChunkedRowBuffer>,
    /// Per history read, `(slot, top)` into `picks_slots`.
    picks_by_read: Vec<Option<(usize, u64)>>,
    /// Shared VRAM candidate pool tables
    /// (`[places * region_rows, max_pool_blocks + max_segments, 2]`, I32),
    /// one per non-overlapping live-interval slot.
    pool_slots: Vec<ChunkedRowBuffer>,
    /// Per history read, `(slot, pool_blocks)` into `pool_slots`.
    pool_by_read: Vec<Option<(usize, u64)>>,
}

impl GroupBuffers {
    /// A group of `places` places' buffers, allocating split crossing and
    /// merged pass buffers (`merged.experts`, `merged.table`) elastically when
    /// `split_layers` is `Some` (prompt groups) and zero pass storage when
    /// `None` (decode floor), bounded by the device's `max_allocation`.
    pub(super) fn new(
        prepared: &PreparedTargetGraphs,
        charges: &seismic::Charges,
        places: usize,
        split_layers: Option<&super::SplitLayers>,
    ) -> Result<Self, AllocationError> {
        let max_allocation_bytes = charges.device().info().limits().max_allocation.bytes();
        Self::new_with_max_allocation(prepared, charges, places, split_layers, max_allocation_bytes)
    }

    /// Like [`Self::new`], bounding every individual backing allocation by
    /// `max_allocation_bytes`.
    pub(super) fn new_with_max_allocation(
        prepared: &PreparedTargetGraphs,
        charges: &seismic::Charges,
        places: usize,
        split_layers: Option<&super::SplitLayers>,
        max_allocation_bytes: u64,
    ) -> Result<Self, AllocationError> {
        let invariant = |detail: String| AllocationError::Plan(crate::InvariantError { context: "group buffers", detail });
        let region_rows = prepared.region_start(1);
        let extents = prepared.group_extents(places);
        let mut split_chunk_places = places.max(1);
        let split = split_layers
            .map(|layers| {
                let per_place = layers.at_rows(region_rows);
                // Determine a single uniform chunk size across all split
                // crossing/inverse and prompt_routes buffers so every merge
                // set stays inside one chunk of every buffer it reads/writes.
                let mut max_place_bytes = 0u64;
                for (element, ext) in per_place
                    .crossing
                    .iter()
                    .chain(std::iter::once(&per_place.merged.inverse))
                {
                    let bytes = element.canonical_byte_len(ext).map_err(|error| invariant(error.to_string()))?;
                    max_place_bytes = max_place_bytes.max(bytes);
                }
                for block in &prepared.served {
                    if block.form.streams {
                        if let Some(layer) = &block.split {
                            let (element, ext) = layer.at_rows(region_rows).crossing.routes;
                            let bytes = element.canonical_byte_len(&ext).map_err(|error| invariant(error.to_string()))?;
                            max_place_bytes = max_place_bytes.max(bytes);
                        }
                    }
                }
                split_chunk_places = chunk_places_for_limit(
                    places,
                    max_place_bytes,
                    max_allocation_bytes,
                    Some(prepared.passes.launches()),
                )?;
                let (element, table_extents) = &per_place.merged.table;
                let count = i32::try_from(table_extents[0])
                    .map_err(|_| invariant("a pass's rows exceed i32".to_owned()))?;
                let counts = (0..count).flat_map(i32::to_le_bytes).collect::<Vec<_>>();
                let table = seismic::Tensor::from_host(charges, *element, table_extents, &counts)
                    .map_err(AllocationError::Tensor)?;
                let alloc_split = |(el, ext): &Extents| {
                    let place_elems = ext.iter().copied().try_fold(1u64, u64::checked_mul).ok_or_else(|| {
                        invariant("split buffer element count overflows".to_owned())
                    })?;
                    ChunkedRowBuffer::zeros_flat(
                        charges,
                        *el,
                        place_elems,
                        places,
                        split_chunk_places,
                        region_rows,
                    )
                };
                Ok::<_, AllocationError>(ChunkedSplitValues {
                    crossing: per_place.crossing.try_map(alloc_split)?,
                    experts: if prepared.group.pass_experts_shared {
                        seismic::Tensor::shared(
                            charges,
                            per_place.merged.experts.0,
                            &per_place.merged.experts.1,
                        )
                        .map_err(AllocationError::Tensor)?
                    } else {
                        zeros(charges, &per_place.merged.experts)?
                    },
                    inverse: alloc_split(&per_place.merged.inverse)?,
                    table,
                })
            })
            .transpose()?;
        let blocks = match &split {
            Some(buffers) => {
                prepared
                    .served
                    .iter()
                    .map(|block| {
                        block
                            .split
                            .as_ref()
                            .map(|layer| buffers.view(&layer.at_rows(region_rows)))
                            .transpose()
                    })
                    .collect::<Result<Vec<_>, String>>()
                    .map_err(invariant)?
            }
            // No block splits.
            None => Vec::new(),
        };
        let prompt_routes = if split.is_some() && prepared.served.iter().any(|block| block.form.streams && block.split.is_some()) {
            (0..super::PROMPT_ROUTE_SLOTS)
                .map(|_| {
                    let blocks = prepared
                        .served
                        .iter()
                        .map(|block| {
                            if block.form.streams {
                                block
                                    .split
                                    .as_ref()
                                    .map(|layer| {
                                        let routes_ext = layer.at_rows(region_rows).crossing.routes;
                                        ChunkedRowBuffer::shared_with_chunk_places(
                                            charges,
                                            &routes_ext,
                                            places,
                                            split_chunk_places,
                                            region_rows,
                                        )
                                    })
                                    .transpose()
                            } else {
                                Ok(None)
                            }
                        })
                        .collect::<Result<Vec<_>, AllocationError>>()?;
                    Ok(PromptRoutesSlot {
                        in_use: Arc::new(std::sync::atomic::AtomicBool::new(false)),
                        blocks,
                    })
                })
                .collect::<Result<Vec<_>, AllocationError>>()?
        } else {
            Vec::new()
        };
        let allocate = |value: &Option<Extents>| {
            value
                .as_ref()
                .map(|value| ChunkedRowBuffer::zeros(charges, value, places, region_rows, max_allocation_bytes))
                .transpose()
        };
        let operands = match &extents.operand_carry {
            None => Vec::new(),
            Some(([rows, quantized], carry_places)) => (0..*carry_places)
                .map(|_| {
                    let pair = || Ok::<_, AllocationError>([zeros(charges, rows)?, zeros(charges, quantized)?]);
                    Ok::<_, AllocationError>([pair()?, pair()?])
                })
                .collect::<Result<_, _>>()?,
        };
        let picks_slots = extents
            .picks
            .iter()
            .map(|ext| ChunkedRowBuffer::zeros(charges, ext, places, region_rows, max_allocation_bytes))
            .collect::<Result<Vec<_>, _>>()?;
        let pool_slots = extents
            .pool
            .iter()
            .map(|ext| ChunkedRowBuffer::zeros(charges, ext, places, region_rows, max_allocation_bytes))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            places,
            region_rows,
            split_chunk_places,
            taps: allocate(&extents.taps)?,
            per_layer_rows: allocate(&extents.per_layer)?,
            token_rows: allocate(&extents.tokens)?,
            kept_guesses: allocate(&extents.guesses)?,
            split,
            blocks,
            prompt_routes,
            operands,
            picks_slots,
            picks_by_read: extents.picks_by_read,
            pool_slots,
            pool_by_read: extents.pool_by_read,
        })
    }

    /// The shared VRAM picks buffer and `top` width of history read `read`.
    pub(crate) fn picks(&self, read: usize) -> Result<(&ChunkedRowBuffer, u64), String> {
        let (slot, top) = self
            .picks_by_read
            .get(read)
            .and_then(|entry| *entry)
            .ok_or_else(|| format!("history read {read} has no VRAM picks table"))?;
        let buf = self
            .picks_slots
            .get(slot)
            .ok_or_else(|| format!("history read {read} picks slot {slot} out of bounds"))?;
        Ok((buf, top))
    }

    /// The shared VRAM candidate pool buffer and `pool_blocks` of history read `read`.
    pub(crate) fn pool(&self, read: usize) -> Result<(&ChunkedRowBuffer, u64), String> {
        let (slot, pool_blocks) = self
            .pool_by_read
            .get(read)
            .and_then(|entry| *entry)
            .ok_or_else(|| format!("history read {read} has no VRAM candidate pool table"))?;
        let buf = self
            .pool_slots
            .get(slot)
            .ok_or_else(|| format!("history read {read} pool slot {slot} out of bounds"))?;
        Ok((buf, pool_blocks))
    }

    /// The two operand carries of place `place`'s run (`Self::operands`).
    pub(crate) fn operands(&self, place: usize) -> Result<&[[seismic::Tensor; 2]; 2], String> {
        self.operands.get(place).ok_or_else(|| format!("place {place} of a group holds no operand carries"))
    }

    /// The group's places: one, the floor's, or those `hold_group` granted.
    pub(crate) fn places(&self) -> usize {
        self.places
    }

    /// Rows per place region.
    pub(crate) fn region_rows(&self) -> u64 {
        self.region_rows
    }

    /// Maximum places contained in a single backing chunk of split crossing,
    /// inverse, and `prompt_routes` buffers (`== places` when unchunked).
    pub(crate) fn split_chunk_places(&self) -> usize {
        self.split_chunk_places
    }

    /// Block `index`'s routed layer's views of the crossing and merged
    /// buffers.
    pub(crate) fn split(&self, index: usize) -> Result<&ChunkedSplitValues, String> {
        self.blocks
            .get(index)
            .and_then(Option::as_ref)
            .ok_or_else(|| format!("block {index} splits without a routed layer"))
    }

    /// Acquire an exclusive host-visible per-layer route buffer slot for a
    /// grouped prefill chain, if one is configured and free.
    pub(crate) fn acquire_prompt_routes(&self) -> Option<PromptRoutesLease> {
        for slot in &self.prompt_routes {
            if slot
                .in_use
                .compare_exchange(
                    false,
                    true,
                    std::sync::atomic::Ordering::AcqRel,
                    std::sync::atomic::Ordering::Acquire,
                )
                .is_ok()
            {
                return Some(PromptRoutesLease {
                    in_use: Arc::clone(&slot.in_use),
                    blocks: slot.blocks.clone(),
                });
            }
        }
        None
    }

    /// The buffers the group owns (all backing chunk tensors).
    pub(crate) fn storage(&self) -> impl Iterator<Item = &seismic::Tensor> {
        let split = self.split.iter().flat_map(ChunkedSplitValues::storage);
        let prompt_routes = self
            .prompt_routes
            .iter()
            .flat_map(|slot| slot.blocks.iter().flatten().flat_map(|buf| buf.chunks().iter()));
        let operands = self.operands.iter().flatten().flatten();
        let picks = self.picks_slots.iter().flat_map(|buf| buf.chunks().iter());
        let pool = self.pool_slots.iter().flat_map(|buf| buf.chunks().iter());
        self.taps
            .iter()
            .chain(&self.per_layer_rows)
            .chain(&self.token_rows)
            .chain(&self.kept_guesses)
            .flat_map(|buf| buf.chunks().iter())
            .chain(split)
            .chain(prompt_routes)
            .chain(operands)
            .chain(picks)
            .chain(pool)
    }
}

impl BoundTargetGraphs {
    /// The buffers of a chain of `launches` launches: the held elastic prompt
    /// group when present and wide enough (covering both 1-place prefill and
    /// multi-place chains with elastic `PassBuffers`), otherwise the decode
    /// floor for 1 launch.
    pub(crate) fn group(&self, launches: usize) -> Result<Arc<GroupBuffers>, String> {
        if let Some(held) = self.held.borrow().clone() {
            if held.places() >= launches {
                return Ok(held);
            }
        }
        match launches {
            1 => Ok(self.floor.clone()),
            _ => Err(format!("a chain of {launches} launches without a group held")),
        }
    }

    /// Per-contract demand a group of `places` places' buffers hold beside the
    /// floor's (`hold_group`): none of one place when no block splits and the
    /// shared startup arena already covers 1-place prefill workspace.
    pub(crate) fn group_demand(&self, places: usize) -> Result<crate::memory::ClaimDemand, String> {
        self.group_demand_for(places, None)
    }

    /// Row-bucketed variant of [`Self::group_demand`]: sizes the 1-place
    /// elastic prefill arena to `max_rows` when `places == 1` and
    /// `max_rows.is_some()`.
    pub(crate) fn group_demand_for(
        &self,
        places: usize,
        max_rows: Option<u64>,
    ) -> Result<crate::memory::ClaimDemand, String> {
        self.prepared
            .group_demand_for_beyond(places, max_rows, self.covered_workspace_bytes)
    }

    /// Elastic prefill arena bytes required for `(places, max_rows)` beyond
    /// `covered_workspace_bytes`, or `0` when the shared startup arena covers it.
    pub(crate) fn prefill_arena_bytes_for(&self, places: usize, max_rows: Option<u64>) -> u64 {
        self.prepared
            .prefill_arena_bytes_for(places, max_rows, self.covered_workspace_bytes)
    }

    /// Workspace bytes already covered by every target slot's shared startup
    /// arena (`AllocatedResources::arena`), or `0` when the target family's
    /// decode floor workspace is `0`.
    pub(crate) fn covered_workspace_bytes(&self) -> u64 {
        self.covered_workspace_bytes
    }

    /// Unified elastic prefill workspace arena currently held for a prompt
    /// group, if any.
    pub(crate) fn prefill_arena(&self) -> Option<Arc<seismic::NativeGraphArena>> {
        self.prefill_arena.borrow().clone()
    }

    /// Hold a group of `places` places' buffers and unified elastic prefill
    /// workspace arena in place of any held now (`group_bytes`). A failure
    /// keeps the buffers held before.
    pub(crate) fn hold_group(
        &self,
        charges: &seismic::Charges,
        places: std::num::NonZeroUsize,
        max_rows: Option<u64>,
    ) -> Result<(), AllocationError> {
        let held = (places.get() > 1 || self.split_layers.is_some())
            .then(|| GroupBuffers::new(&self.prepared, charges, places.get(), self.split_layers.as_ref()).map(Arc::new))
            .transpose()?;
        let arena_bytes = self
            .prepared
            .prefill_arena_bytes_for(places.get(), max_rows, self.covered_workspace_bytes);
        let prefill_arena = if arena_bytes > 0 {
            let reusable = self
                .prefill_arena
                .borrow()
                .as_ref()
                .filter(|arena| arena.bytes() >= arena_bytes)
                .cloned();
            match reusable {
                Some(arena) => Some(arena),
                None => Some(Arc::new(
                    self.prepared
                        .family()
                        .new_arena(charges, arena_bytes)
                        .map_err(AllocationError::Workflow)?,
                )),
            }
        } else {
            self.prefill_arena.borrow().clone()
        };
        if let Some(bar) = &self.block_attn_res {
            bar.hold_group(charges, places)?;
        }
        *self.held.borrow_mut() = held;
        *self.prefill_arena.borrow_mut() = prefill_arena;
        Ok(())
    }

    /// Detach a group's buffers and elastic prefill arena synchronously,
    /// returning a `Send` drop closure so the caller can hand actual
    /// deallocation (including `Contract::Shared` pinned host backing) to the
    /// existing `Releases` worker.
    pub(crate) fn take_group(&self) -> Option<Box<dyn FnOnce() + Send>> {
        let held = self.held.borrow_mut().take();
        let prefill_arena = self.prefill_arena.borrow_mut().take();
        let bar_group = self.block_attn_res.as_ref().and_then(|bar| bar.take_group());
        if held.is_none() && prefill_arena.is_none() && bar_group.is_none() {
            return None;
        }
        Some(Box::new(move || {
            drop(held);
            drop(prefill_arena);
            drop(bar_group);
        }))
    }

    /// The floor's buffers alone held again: a group's buffers and elastic
    /// prefill arena are released synchronously (error-recovery path).
    pub(crate) fn release_group(&self) {
        if let Some(release) = self.take_group() {
            release();
        }
    }

    /// Visit the graph constants and buffers the bindings hold.
    pub(crate) fn visit_constants(&self, visit: &mut dyn FnMut(&seismic::Tensor)) {
        let held = self.held.borrow();
        self.constants
            .iter()
            .chain(self.floor.storage())
            .chain(held.iter().flat_map(|held| held.storage()))
            .chain(self.notice.iter().map(SelectionNotice::copies))
            .chain(self.block_attn_res.iter().flat_map(|bar| bar.constant_tensors()))
            .for_each(visit);
    }

    /// The host heap the bindings hold beyond the prepared graphs they
    /// share: each binding's own (`BoundNativeGraphPlan::host_heap`) and the
    /// vectors that hold the blocks' bindings, at their capacities. The
    /// nodes of the two small maps of entry bindings are the allocator's
    /// and are not in it.
    pub(super) fn host_heap(&self) -> Result<HostHeap, String> {
        let entries = self.entry_bound.values().chain(
            self.per_layer
                .iter()
                .flat_map(|per_layer| per_layer.bound.values()),
        );
        let blocks = self.bound.iter().flat_map(|block| {
            let runs = block.runs.iter().chain(&block.untapped).map(|(_, bound)| bound);
            runs.chain(block.passes.iter().map(|(_, bound)| bound))
        });
        let bindings = entries
            .chain(blocks)
            .try_fold(HostHeap::default(), |heap, bound| {
                heap.plus(bound.host_heap())
            })
            .ok_or("bound graph heap overflows")?;
        // Each block's vectors were made with exactly its graphs' capacity,
        // and the outer one with the blocks'.
        let held = self
            .bound
            .iter()
            .map(|block| GraphCounts {
                runs: block.runs.capacity(),
                passes: block.passes.capacity(),
                untapped: block.untapped.capacity(),
            })
            .collect::<Vec<_>>();
        if self.bound.capacity() != held.len() {
            return Err("the blocks' bindings are held in more than their vector".into());
        }
        bindings
            .plus(block_binding_storage(&held)?)
            .ok_or_else(|| "bound graph heap overflows".to_owned())
    }
}

/// Block `index`'s `graphs` of one kind, bound once per distinct `key(class)`
/// to the resident weights, bank parts and constants it reads statically, in
/// ascending key order with exact vector capacity. Classes sharing a binding
/// key are verified compatible with the shared static binding.
pub(super) fn bind_block_graphs<K: Copy + std::fmt::Debug, B: Ord + Copy + std::fmt::Debug, P>(
    graphs: &[(K, Arc<PreparedTargetBlockGraph<P>>)],
    index: usize,
    resident: &ResidentTarget,
    charges: &seismic::Charges,
    constants: &mut ConstantTensors,
    key: impl Fn(K) -> B,
) -> Result<Vec<(B, BoundNativeGraphPlan)>, String> {
    let mut by_key: BTreeMap<B, BoundNativeGraphPlan> = BTreeMap::new();
    for (class, graph) in graphs {
        let bkey = key(*class);
        if let Some(existing) = by_key.get(&bkey) {
            existing.check_compatible(&graph.plan).map_err(|error| {
                format!(
                    "target graph static binding compatibility class {class:?} key {bkey:?} block {index}: {error}"
                )
            })?;
            continue;
        }
        let constant_tensors = graph
            .constants
            .iter()
            .map(|constant| Ok((constant.port(), constants.tensor(constant)?)))
            .collect::<Result<Vec<_>, String>>()?;
        let fixed = graph
            .weights
            .iter()
            .map(|(weight, port)| {
                // A graph shared by equal-shape blocks names its roles
                // relative to its block; each block binds its own.
                let role = WeightRole {
                    scope: block_scope(weight.role.scope, index)?,
                    kind: weight.role.kind,
                };
                Ok((port, resident.bound(role, weight.part)?))
            })
            // Placed and windowed bank parts are bound per run or per window.
            .chain(graph.banks.iter().filter(|(bank, _)| !bank.part.placed() && !bank.part.windowed()).map(|(bank, port)| {
                let scope = block_scope(bank.scope, index)?;
                Ok((port, resident.bank_part(BankPort { scope, ..*bank })?))
            }))
            .chain(constant_tensors.iter().map(|(port, tensor)| Ok((*port, tensor))))
            .collect::<Result<Vec<_>, String>>()?;
        let bound_plan = graph.plan.bind_static(charges, &fixed).map_err(|error| {
            format!("target graph static binding class {class:?} block {index}: {error}")
        })?;
        by_key.insert(bkey, bound_plan);
    }
    let mut bound = Vec::with_capacity(by_key.len());
    bound.extend(by_key);
    Ok(bound)
}

/// A block's bound graphs, deduplicated by `(rows, Topology)` for run and
/// untapped graphs and keyed by `rows` for passes: a vector of exact capacity
/// for each kind, matching what the plan counted (`block_binding_storage`).
pub(super) struct BlockBindings {
    pub(super) runs: Vec<(BindingKey, BoundNativeGraphPlan)>,
    pub(super) passes: Vec<(u64, BoundNativeGraphPlan)>,
    pub(super) untapped: Vec<(BindingKey, BoundNativeGraphPlan)>,
}

/// The bound per-layer entry of a per-layer model.
pub(crate) struct BoundPerLayerEntry {
    /// The graph per row class, bound to its weights.
    pub(super) bound: BTreeMap<u64, BoundNativeGraphPlan>,
    /// The table whose rows each step gathers, streamed: the resident
    /// target's.
    pub table: std::rc::Rc<StreamedTable>,
    /// The per-layer rows the entry computed for single tokens, kept in the
    /// floor's rows a single-row step leaves unwritten
    /// (`GroupBuffers::per_layer_rows`).
    pub token_rows: TokenRows,
}

/// Where a single-row step of a text token finds its per-layer row. A text
/// token's per-layer row is its own alone, so the row a step computed for a
/// token stays where the step wrote it, and a later single-row step of the
/// token reads it there instead of running the entry. The rows held are the
/// per-layer rows after the first, the last row the first slot; a step of
/// more rows writes over the ones its rows cover.
pub(crate) struct TokenRows(std::sync::Mutex<crate::slot_directory::SlotDirectory>);

/// Where a single-row step of a token finds its per-layer row.
pub(crate) enum TokenRow {
    /// An earlier step wrote it into this slot.
    Held(usize),
    /// No slot holds it, and this one is free: the step that writes it
    /// there holds it (`TokenRows::hold`).
    Free(usize),
    /// No slot holds it, and none is free.
    None,
}

impl TokenRows {
    /// Rows of `tokens` tokens, in `slots` slots.
    pub(super) fn new(tokens: u64, slots: usize) -> Self {
        Self(std::sync::Mutex::new(
            crate::slot_directory::SlotDirectory::new(
                tokens,
                slots as u64,
                1,
                crate::planning::DirectoryForm::Dense,
            ),
        ))
    }

    /// Where a single-row step of `token` finds its per-layer row.
    pub(crate) fn find(&self, token: u64) -> Result<TokenRow, String> {
        let mut slots = self.0.lock().expect("token rows lock");
        if !slots.has_row(token) {
            return Err(format!("token {token} has no per-layer row"));
        }
        Ok(match slots.use_slot(token) {
            Some(slot) => TokenRow::Held(slot as usize),
            None => slots
                .free(|_| false)
                .map_or(TokenRow::None, |(slot, _)| TokenRow::Free(slot)),
        })
    }

    /// The step that writes `token`'s row into the free slot `slot` is
    /// queued: steps after it find the row there.
    pub(crate) fn hold(&self, token: u64, slot: usize) {
        self.0
            .lock()
            .expect("token rows lock")
            .hold(token, slot, true);
    }

    /// A step writes other rows over the slots `slots`.
    pub(crate) fn overwrite(&self, slots: std::ops::Range<usize>) {
        let mut held = self.0.lock().expect("token rows lock");
        for slot in slots {
            held.release(slot);
        }
    }
}

impl BoundTargetGraphs {
    pub(crate) fn runtime_scratch_bytes(&self) -> Result<u64, String> {
        match &self.prepared.block_attn_res {
            Some(bar) => super::block_attn_res_graph::block_attn_res_runtime_scratch_bytes(
                self.prepared.passes.region,
                self.prepared.max_segments.max(1),
                bar.schedule.blocks.len(),
            ),
            None => Ok(0),
        }
    }

    pub(crate) fn constant_bytes(&self) -> Result<u64, &'static str> {
        let mut bytes = Some(0u64);
        self.visit_constants(&mut |tensor| bytes = bytes.and_then(|bytes| bytes.checked_add(tensor.storage_bytes())));
        if let Some(bar) = &self.block_attn_res {
            bytes = bytes.and_then(|b| b.checked_add(bar.workspace_arena_bytes()));
        }
        let scratch = self
            .runtime_scratch_bytes()
            .map_err(|_| "target graph runtime scratch charge overflows")?;
        if scratch > 0 {
            bytes = bytes.and_then(|b| b.checked_add(scratch));
        }
        bytes.ok_or("target graph constant charge overflows")
    }

    pub(crate) fn entry(
        &self,
        rows: u64,
        source: EntryTokens,
    ) -> Result<(&PreparedTargetEntryGraph, &BoundNativeGraphPlan), String> {
        let key = (rows, source);
        let graph = self
            .prepared
            .entries
            .get(&key)
            .ok_or_else(|| format!("target embedding class {key:?} was not sealed"))?;
        let bound = self
            .entry_bound
            .get(&key)
            .ok_or_else(|| format!("target embedding class {key:?} was not bound"))?;
        Ok((graph, bound))
    }

    /// The per-layer entry graph of row class `rows`, of a per-layer model.
    #[allow(clippy::type_complexity)]
    pub(crate) fn per_layer_entry(
        &self,
        rows: u64,
    ) -> Option<
        Result<
            (
                &PreparedPerLayerEntryGraph,
                &BoundNativeGraphPlan,
                &BoundPerLayerEntry,
            ),
            String,
        >,
    > {
        let per_layer = self.per_layer.as_ref()?;
        Some(
            self.prepared
                .per_layer_entries
                .get(&rows)
                .zip(per_layer.bound.get(&rows))
                .map(|(graph, bound)| (graph, bound, per_layer))
                .ok_or_else(|| format!("per-layer entry class {rows} was not sealed and bound")),
        )
    }

    /// Block `index`'s graph of a run's `stage` of its class, in a launch
    /// some of whose rows demand features (`tapped`) or none: a tapped
    /// block's untapped graph in the latter (`BlockGraphs::untapped`), as a
    /// load without the drafter runs it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn block(
        &self,
        rows: u64,
        segments: u64,
        slots: u64,
        listed: u64,
        scored: bool,
        index: usize,
        stage: RunStage,
        tapped: bool,
    ) -> Result<(&PreparedTargetBlockGraph, &BoundNativeGraphPlan), String> {
        let keeps = *self
            .prepared
            .keeps
            .get(index)
            .ok_or_else(|| format!("target block {index} does not exist"))?;
        let axes = self
            .prepared
            .stage_axes
            .of(index, crate::programs::graph::RowForm::of(rows), stage);
        let key = (
            axes.project(block_class(keeps, rows, segments, slots, listed, scored)),
            Stage::Run(stage),
        );
        match super::classes::uses_untapped(
            self.prepared.block_taps(index).positions().any(),
            rows,
            self.prepared.untapped_rows,
            tapped,
        ) {
            false => self.staged(index, key),
            true => sealed_and_bound(
                &self.prepared.blocks_by_class[index].untapped,
                &self.bound[index].untapped,
                index,
                key,
                binding_key(key),
            ),
        }
    }

    /// Block `index`'s fill, sealed once (`once_class`).
    pub(crate) fn fill(&self, index: usize) -> Result<(&PreparedTargetBlockGraph, &BoundNativeGraphPlan), String> {
        self.staged(index, once_class(self.prepared.passes.rows(), OnceStage::Fill))
    }

    /// Block `index`'s pass in a chain of `launches` launches and its rows
    /// (`Passes::of_chain`).
    pub(crate) fn pass(
        &self,
        index: usize,
        launches: usize,
    ) -> Result<(&PreparedTargetBlockGraph<PassGraph>, &BoundNativeGraphPlan, u64), String> {
        let rows = self.prepared.passes.of_chain(launches);
        let (graph, bound) = sealed_and_bound(
            &self.prepared.blocks_by_class[index].passes,
            &self.bound[index].passes,
            index,
            rows,
            rows,
        )?;
        Ok((graph, bound, rows))
    }

    /// The passes a group runs (`group_pass_rows`).
    pub(crate) fn passes(&self) -> Passes {
        self.prepared.passes
    }

    /// Block `index`'s graph of a run's stage of class `key`.
    fn staged(
        &self,
        index: usize,
        key: StagedClass,
    ) -> Result<(&PreparedTargetBlockGraph, &BoundNativeGraphPlan), String> {
        sealed_and_bound(
            &self.prepared.blocks_by_class[index].runs,
            &self.bound[index].runs,
            index,
            key,
            binding_key(key),
        )
    }
}

/// Block `index`'s graph of `key` among its sealed `graphs` of one kind, and
/// its static binding of `bkey` among their deduplicated `bound`.
fn sealed_and_bound<'g, K: Ord + std::fmt::Debug, B: Ord + std::fmt::Debug, P>(
    graphs: &'g [(K, Arc<PreparedTargetBlockGraph<P>>)],
    bound: &'g [(B, BoundNativeGraphPlan)],
    index: usize,
    key: K,
    bkey: B,
) -> Result<(&'g PreparedTargetBlockGraph<P>, &'g BoundNativeGraphPlan), String> {
    let graph = graphs
        .binary_search_by(|(class, _)| class.cmp(&key))
        .map(|at| graphs[at].1.as_ref())
        .map_err(|_| format!("target graph {key:?} of block {index} was not sealed"))?;
    let bound = bound
        .binary_search_by(|(class, _)| class.cmp(&bkey))
        .map(|at| &bound[at].1)
        .map_err(|_| format!("target graph binding {bkey:?} of block {index} was not bound"))?;
    Ok((graph, bound))
}
