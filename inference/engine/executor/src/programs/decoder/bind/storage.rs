//! Physical decoder slot layouts. Every backing has one declaration for
//! reservation and allocation. Reshaped aliases do not reserve storage.

use super::super::builder::{SelectionMode, MAX_CERTIFIED_ROWS};
use super::*;
use crate::memory::ClaimDemand;

mod block_attention;
pub(super) use block_attention::BlockAttentionKey;
pub(in crate::programs::decoder) use block_attention::{BlockAttentionScratch, block_attention_bytes};

/// Allocation and device-free sizing traverse the very same physical shapes.
/// A reshape creates an alias and therefore never asks the layout for bytes.
pub(super) trait ScratchView: Sized {
    fn reshape(&self, shape: &[u64]) -> Result<Self, String>;
}

impl ScratchView for Tensor {
    fn reshape(&self, shape: &[u64]) -> Result<Self, String> {
        Tensor::reshape(self, shape).map_err(|error| error.to_string())
    }
}

pub(super) enum Initial {
    Zero,
    Upload,
    UploadZero,
    SharedZero,
    UnitScale,
    FirstStream,
    IdentityRows,
    ResidentExperts,
    Temperature,
}

/// Layout-only projections cannot refuse a physical allocation. Live layouts
/// must keep the driver's typed failure until the scheduler sees it.
pub(super) trait LayoutFailure: From<String> + From<&'static str> {
    fn allocating(self, name: &str) -> Self;
}

impl LayoutFailure for String {
    fn allocating(self, name: &str) -> Self {
        format!("allocate {name}: {self}")
    }
}

#[derive(Debug)]
pub(crate) struct StorageFailure(crate::SubmitError);

impl StorageFailure {
    pub(in crate::programs::decoder) fn context(self, operation: &str) -> Self {
        match self.0 {
            crate::SubmitError::Device(crate::DeviceError::Execution(detail)) => {
                Self::from(format!("{operation}: {detail}"))
            }
            _ => self,
        }
    }
}

impl LayoutFailure for StorageFailure {
    fn allocating(self, name: &str) -> Self {
        self.context(&format!("allocate {name}"))
    }
}

impl From<seismic::TensorError> for StorageFailure {
    fn from(error: seismic::TensorError) -> Self {
        Self(crate::SubmitError::from_tensor(error))
    }
}

impl From<String> for StorageFailure {
    fn from(detail: String) -> Self {
        Self(crate::SubmitError::execution(detail))
    }
}

impl From<&'static str> for StorageFailure {
    fn from(detail: &'static str) -> Self {
        Self::from(detail.to_owned())
    }
}

impl From<StorageFailure> for crate::SubmitError {
    fn from(error: StorageFailure) -> Self {
        error.0
    }
}

impl std::fmt::Display for StorageFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(&self.0, f)
    }
}

pub(super) trait BufferLayout {
    type Error: LayoutFailure;
    type Buffer: ScratchView + Clone;
    type Owner;
    fn owner(&self) -> Self::Owner;
    fn allocate(
        &self,
        init: Initial,
        element: Element,
        shape: &[u64],
    ) -> Result<Self::Buffer, Self::Error>;

    fn zeros(&self, element: Element, shape: &[u64]) -> Result<Self::Buffer, Self::Error> {
        self.allocate(Initial::Zero, element, shape)
    }

    fn upload(&self, element: Element, shape: &[u64]) -> Result<Self::Buffer, Self::Error> {
        self.allocate(Initial::Upload, element, shape)
    }

    fn shared_zero(&self, element: Element, shape: &[u64]) -> Result<Self::Buffer, Self::Error> {
        self.allocate(Initial::SharedZero, element, shape)
    }
}

impl BufferLayout for Charges {
    type Buffer = Tensor;
    type Error = StorageFailure;
    type Owner = Charges;
    fn owner(&self) -> Charges {
        self.share()
    }

    fn allocate(&self, init: Initial, element: Element, shape: &[u64]) -> Result<Tensor, StorageFailure> {
        let failure = StorageFailure::from;
        match init {
            Initial::Zero => Tensor::zeros(self, element, shape).map_err(failure),
            Initial::Upload => Tensor::upload(self, element, shape).map_err(failure),
            Initial::UploadZero => {
                let (bytes, _) =
                    Tensor::canonical_layout(element, shape).map_err(|e| failure(e))?;
                let len = usize::try_from(bytes).map_err(|_| "upload extent exceeds usize")?;
                upload_from_host(self, element, shape, &vec![0u8; len]).map_err(failure)
            }
            Initial::SharedZero => {
                let mut tensor = Tensor::shared(self, element, shape).map_err(failure)?;
                let len = usize::try_from(tensor.byte_len())
                    .map_err(|_| "shared extent exceeds usize")?;
                tensor.write_from_host(&vec![0; len]).map_err(failure)?;
                Ok(tensor)
            }
            Initial::UnitScale => {
                let bytes: Vec<u8> = (0..shape[0]).flat_map(|_| 1.0f32.to_le_bytes()).collect();
                Tensor::from_host(self, element, shape, &bytes).map_err(failure)
            }
            Initial::FirstStream => {
                let [rows, streams] = *shape else { unreachable!("Sinkhorn seed has two axes") };
                let bytes = crate::operators::streams::initial_pre(rows, streams)?;
                Tensor::from_host(self, element, shape, &bytes).map_err(failure)
            }
            Initial::IdentityRows => {
                let count = u32::try_from(shape[0]).map_err(|_| "identity rows exceed u32")?;
                let rows: Vec<u32> = (0..count).collect();
                let bytes = u32_bytes(&rows);
                let tensor = Tensor::from_host(self, element, shape, &bytes).map_err(failure)?;
                seismic::kernel::record_host_tensor_shadow(&tensor, &bytes);
                seismic::kernel::certify_host_indices_u32(&tensor, &rows, shape[0], None)
                    .map_err(|e| format!("certify identity rows: {e}"))?;
                Ok(tensor)
            }
            Initial::ResidentExperts => {
                let count =
                    i32::try_from(shape[0]).map_err(|_| "resident expert count exceeds i32")?;
                // ExpertSlot::Tier(e) has encoding -2 - e.
                let bytes = i32_bytes(&(0..count).map(|e| -2 - e).collect::<Vec<_>>());
                let tensor = Tensor::from_host(self, element, shape, &bytes).map_err(failure)?;
                seismic::kernel::record_host_tensor_shadow(&tensor, &bytes);
                Ok(tensor)
            }
            Initial::Temperature => {
                upload_from_host(self, element, shape, &f32_bytes(&[1.0])).map_err(failure)
            }
        }
    }
}

#[derive(Clone)]
struct ProjectedView {
    element: Element,
    bytes: u64,
}

impl ProjectedView {
    fn new(element: Element, shape: &[u64]) -> Result<Self, String> {
        let (bytes, _) = Tensor::canonical_layout(element, shape).map_err(|e| e.to_string())?;
        Ok(Self { element, bytes })
    }
}

impl ScratchView for ProjectedView {
    fn reshape(&self, shape: &[u64]) -> Result<Self, String> {
        let view = Self::new(self.element, shape)?;
        if view.bytes != self.bytes {
            return Err(format!("scratch view {shape:?} changes its backing size"));
        }
        Ok(view)
    }
}

#[derive(Clone, Copy, Default)]
struct Backings {
    claim: ClaimDemand,
    largest: u64,
}

impl Backings {
    fn most(self, other: Self) -> Self {
        Self {
            claim: ClaimDemand {
                device: self.claim.device.max(other.claim.device),
                upload: self.claim.upload.max(other.claim.upload),
                shared: self.claim.shared.max(other.claim.shared),
                ..Default::default()
            },
            largest: self.largest.max(other.largest),
        }
    }
}

#[derive(Default)]
struct StorageProjection<'a>(std::cell::Cell<Backings>, Option<&'a seismic::Device>);

impl BufferLayout for StorageProjection<'_> {
    type Buffer = ProjectedView;
    type Error = String;
    type Owner = ();
    fn owner(&self) {}

    fn allocate(
        &self,
        init: Initial,
        element: Element,
        shape: &[u64],
    ) -> Result<ProjectedView, String> {
        let view = ProjectedView::new(element, shape)?;
        let mut storage = self.0.get();
        let total = match init {
            Initial::Upload | Initial::UploadZero | Initial::Temperature => {
                &mut storage.claim.upload
            }
            Initial::SharedZero => &mut storage.claim.shared,
            Initial::Zero
            | Initial::UnitScale
            | Initial::FirstStream
            | Initial::IdentityRows
            | Initial::ResidentExperts => &mut storage.claim.device,
        };
        let bytes = match init {
            Initial::Upload
            | Initial::UploadZero
            | Initial::Temperature
            | Initial::SharedZero => view.bytes,
            _ => self.1.map_or(view.bytes, |device| device.backing_bytes_for_allocation(view.bytes)),
        };
        *total = total
            .checked_add(bytes)
            .ok_or("decoder allocation size overflows")?;
        storage.largest = storage.largest.max(view.bytes);
        self.0.set(storage);
        Ok(view)
    }
}

pub(super) fn progressive<L: BufferLayout>(
    layout: &L,
    decoder: &Decoder,
    rows: usize,
) -> Result<ProgressiveReadoutScratch<L::Buffer>, L::Error> {
    let act_elem = match decoder.activation_dtype {
        ActivationDType::F16 => Element::f16(),
        ActivationDType::BF16 => Element::bf16(),
    };
    let o = rows.max(1) as u64;
    let h = decoder.hidden;
    let v = decoder.active_vocabulary();
    let features = layout
        .zeros(act_elem, &[o, h])
        .map_err(|e| e.allocating("progressive features"))?;
    let coarse = layout
        .zeros(Element::f32(), &[o, v])
        .map_err(|e| e.allocating("progressive coarse"))?;
    let fine = layout
        .zeros(Element::f32(), &[o, v])
        .map_err(|e| e.allocating("progressive fine"))?;
    let threshold_a = layout
        .zeros(Element::f32(), &[o])
        .map_err(|e| e.allocating("progressive threshold_a"))?;
    let threshold_b = layout
        .zeros(Element::f32(), &[o])
        .map_err(|e| e.allocating("progressive threshold_b"))?;
    let length = layout
        .zeros(Element::f32(), &[o])
        .map_err(|e| e.allocating("progressive length"))?;
    Ok(ProgressiveReadoutScratch {
        rows: o as usize,
        features,
        coarse,
        fine,
        threshold_a,
        threshold_b,
        length,
    })
}

pub(super) fn outputs<L: BufferLayout>(
    layout: &L,
    decoder: &Decoder,
    plan: &TargetProgramPlan,
    demand: Demand,
    selection: SelectionMode,
    out_row_count: usize,
    feature_row_count: usize,
    select_row_count: usize,
    token_row_count: usize,
) -> Result<StepOutputBuffers<L::Buffer>, L::Error> {
    declare_outputs(
        plan.feature_layout(decoder.hidden),
        decoder.active_vocabulary(),
        demand,
        selection,
        out_row_count,
        feature_row_count,
        select_row_count,
        token_row_count,
        |name, init, element, shape| layout.allocate(init, element, shape)
            .map_err(|e| e.allocating(name)),
    )
}

/// One declaration owns physical output leases, projected costs and the
/// external ABI. Packed logit rows, feature rows, sampled rows and input token
/// rows are distinct.
#[allow(clippy::too_many_arguments)]
fn declare_outputs<T, E>(
    features: (Element, u64),
    vocabulary: u64,
    demand: Demand,
    selection: SelectionMode,
    out_row_count: usize,
    feature_row_count: usize,
    select_row_count: usize,
    token_row_count: usize,
    mut declare: impl FnMut(&'static str, Initial, Element, &[u64]) -> Result<T, E>,
) -> Result<StepOutputBuffers<T>, E> {
    let o = out_row_count.max(1) as u64;
    let f = feature_row_count.max(1) as u64;
    let sx = select_row_count.max(1) as u64;
    let tr = token_row_count.max(1) as u64;
    let (element, width) = features;
    let features = demand.computes_features()
        .then(|| declare("readout_features", Initial::Zero, element, &[f, width])).transpose()?;
    let logits = demand.computes_logits()
        .then(|| declare("readout_logits", Initial::Zero, Element::f32(), &[o, vocabulary])).transpose()?;
    let (sampled_tokens, sampled_status, selected_packed, token_rows) =
        if selection == SelectionMode::RankMax {
            let maxima = declare("readout_selected", Initial::SharedZero, Element::u32(), &[o, 2])?;
            (None, None, Some(maxima), None)
        } else if selection.samples() {
            let st = declare("sampled_tokens", Initial::SharedZero, Element::i32(), &[sx])?;
            let ss = declare("sampled_status", Initial::SharedZero, Element::u32(), &[sx])?;
            let sp = declare("readout_selected", Initial::SharedZero, Element::i32(), &[sx, 2])?;
            let tr_buf = declare("token_rows", Initial::Upload, Element::i32(), &[tr])?;
            (Some(st), Some(ss), Some(sp), Some(tr_buf))
        } else {
            (None, None, None, None)
        };
    Ok(StepOutputBuffers {
        out_row_count: o as usize,
        feature_row_count: f as usize,
        select_row_count: sx as usize,
        token_row_count: tr as usize,
        features,
        logits,
        sampled_tokens,
        sampled_status,
        selected_packed,
        token_rows,
    })
}

pub(in crate::programs::decoder) fn output_abi(
    decoder: &Decoder,
    plan: &TargetProgramPlan,
    state: Option<&crate::StateResourcePlan>,
    key: &super::super::CompiledPlanKey,
    mut push: impl FnMut(super::super::ExternalPortAbi),
) {
    use super::super::{port_from_canonical_shape, PortAccess};
    let demand = key.step_key.demand();
    let class = key.step_key.row_class;
    let (out, features, selected) = key.workload.as_ref()
        .map_or_else(
            || readout_rows(state, class, demand),
            |w| (w.out_rows, w.feature_rows, w.select_rows),
        );
    let selection = key.selection_mode;
    let tag = format!("sel_{}_mask_{}", selection.as_str(), key.has_mask);
    declare_outputs(
        plan.feature_layout(decoder.hidden),
        decoder.active_vocabulary(),
        demand,
        selection,
        out,
        features,
        selected,
        key.dispatch_rows(),
        |name, _, element, shape| {
            let layout = (name == "readout_selected").then_some(tag.as_str());
            push(port_from_canonical_shape(
                0, name, PortAccess::Write, element, shape, layout, None, None,
            ));
            Ok::<_, std::convert::Infallible>(())
        },
    ).expect("describing an output performs no allocation");
    if key.has_mask {
        let (element, shape, rank, _) =
            Metadata::Mask(decoder.vocabulary.div_ceil(32)).shape(selected.max(1));
        push(port_from_canonical_shape(
            0, "sampling_mask", PortAccess::Read, element, &shape[..rank], None, None, None,
        ));
    }
}

fn allocate_routed_scratch<L: BufferLayout>(
    layout: &L,
    act_elem: Element,
    rows: usize,
    hidden: u64,
    shape: RoutedScratchShape,
    owned: bool,
    is_prefill: bool,
) -> Result<RoutedScratch<L::Buffer>, L::Error> {
    let RoutedScratchShape {
        experts,
        selected,
        features,
        shared,
        latent,
        rotated,
        expert_norm,
        streamed,
    } = shape;
    let m = rows as u64;
    let h = latent.unwrap_or(hidden);
    let latent_input = latent.map(|_| layout.zeros(act_elem, &[m, h])).transpose()?;
    let latent_zero = latent.map(|_| layout.zeros(Element::f32(), &[m, h])).transpose()?;
    let latent_sum = latent.map(|_| layout.zeros(act_elem, &[m, h])).transpose()?;
    let rotated_input = rotated.then(|| layout.zeros(act_elem, &[m, h])).transpose()?;
    let rotated_product = (rotated && !is_prefill)
        .then(|| layout.zeros(act_elem, &[m, selected, features])).transpose()?;
    let published = (expert_norm && !is_prefill)
        .then(|| layout.zeros(act_elem, &[m, selected, h])).transpose()?;
    let normalized = layout
        .zeros(act_elem, &[m, hidden])
        .map_err(|e| e.allocating("routed normalized"))?;
    let shared_choices = |element| layout.shared_zero(element, &[m, selected]);
    let routes = shared_choices(Element::u32())?;
    let local = (if streamed { is_prefill } else { owned })
        .then(|| {
            // Prefill masks nonlocal choices with None. Decode carries a total local Index.
            let element = if is_prefill {
                Element::i32()
            } else {
                Element::u32()
            };
            layout.zeros(element, &[m, selected])
        })
        .transpose()
        .map_err(|e| e.allocating("owned expert choices"))?;
    let sources = if streamed {
        Some(shared_choices(Element::i32())?)
    } else if owned && !is_prefill {
        Some(
            layout
                .zeros(Element::i32(), &[m, selected])
                .map_err(|e| e.allocating("local expert sources"))?,
        )
    } else {
        None
    };
    let scores = layout
        .zeros(Element::f32(), &[m, selected])
        .map_err(|e| e.allocating("routed scores"))?;
    let coefficient = layout
        .zeros(Element::f32(), &[m])
        .map_err(|e| e.allocating("routed coefficient"))?;
    let expert_product = if !is_prefill {
        Some(
            layout
                .zeros(act_elem, &[m, selected, features])
                .map_err(|e| e.allocating("routed expert_product"))?,
        )
    } else {
        None
    };
    let shared_product = if shared > 0 {
        Some(
            layout
                .zeros(act_elem, &[m, shared])
                .map_err(|e| e.allocating("routed shared_product"))?,
        )
    } else {
        None
    };
    let prefill = if is_prefill {
        let b_cap = routed_group_max_blocks(rows, selected, experts);
        let t = ROUTED_TILE_ROWS;
        let counts = layout
            .zeros(Element::u32(), &[experts])
            .map_err(|e| e.allocating("routed counts"))?;
        let order = layout
            .zeros(Element::i32(), &[b_cap, t])
            .map_err(|e| e.allocating("routed order"))?;
        let inverse = layout
            .zeros(Element::i32(), &[m, selected])
            .map_err(|e| e.allocating("routed inverse"))?;
        let blocks = layout
            .zeros(Element::u32(), &[b_cap])
            .map_err(|e| e.allocating("routed blocks"))?;
        let used = layout
            .zeros(Element::u32(), &[1])
            .map_err(|e| e.allocating("routed used"))?;
        let placement = if streamed {
            layout
                .zeros(Element::i32(), &[experts])
                .map_err(|e| e.allocating("grouped expert placement"))?
        } else {
            layout.allocate(Initial::ResidentExperts, Element::i32(), &[experts])?
        };
        let expert_output = layout
            .zeros(act_elem, &[b_cap, t, h])
            .map_err(|e| e.allocating("routed expert_output"))?;
        Some(RoutedPrefillScratch {
            b_cap,
            counts,
            order,
            inverse,
            blocks,
            used,
            placement,
            expert_output,
        })
    } else {
        None
    };
    let normalized_output = prefill.as_ref().filter(|_| expert_norm)
        .map(|group| layout.zeros(act_elem, &[group.b_cap, ROUTED_TILE_ROWS, h])).transpose()?;
    Ok(RoutedScratch {
        site: None,
        latent_input,
        latent_zero,
        latent_sum,
        rotated_input,
        rotated_product,
        published,
        normalized_output,
        normalized,
        local,
        sources,
        routes,
        scores,
        coefficient,
        expert_product,
        shared_product,
        prefill,
    })
}

fn routed_buffers<L: BufferLayout>(
    layout: &L,
    plan: &TargetProgramPlan,
    act_elem: Element,
    h: u64,
    row_class: RowClass,
) -> Result<HashMap<RoutedScratchShape, RoutedScratch<L::Buffer>>, L::Error> {
    let rows = row_class.rows();
    let m = rows as u64;
    let mut routed = HashMap::new();
    for block in plan.blocks() {
        if let Some(shape) = RoutedScratchShape::for_block(block) {
            let buffers = match routed.entry(shape) {
                std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(allocate_routed_scratch(
                        layout,
                        act_elem,
                        rows,
                        h,
                        shape,
                        plan.shard().is_some_and(|s| s.owned_experts.is_some()),
                        row_class.is_prefill(),
                    )?)
                }
            };
            if !row_class.is_prefill() && block.bank().is_some_and(|(_, bank)| bank.cpu_site) {
                let k = shape.selected;
                let site = match &mut buffers.site {
                    Some(site) => site,
                    missing => missing.insert(SiteScratch {
                        rows: layout.shared_zero(Element::f32(), &[m, h])?,
                        assignments: layout.shared_zero(Element::i32(), &[m, k])?,
                        routes: layout.shared_zero(Element::i32(), &[m, k])?,
                        scores: layout.shared_zero(Element::f32(), &[m, k])?,
                        output: layout.shared_zero(Element::f32(), &[m, h])?,
                        published: None,
                    }),
                };
                if matches!(
                    block.feed_forward(),
                    Some(
                        FeedForwardProgramSlot::GeneralRouted(_)
                            | FeedForwardProgramSlot::Parallel(_)
                    )
                ) && site.published.is_none()
                {
                    site.published = Some(layout.zeros(act_elem, &[m, k, h])?);
                }
            }
        }
    }
    Ok(routed)
}

/// Composer slots cover the largest live choice table, grouped dispatch and
/// products. Project the actual local buffers for this row class, including
/// source remapping, site work and each rank's own prefill block capacity.
pub(in crate::programs::decoder) fn routed_slot_bytes(
    plan: &TargetProgramPlan,
    activation: Element,
    hidden: u64,
    row_class: RowClass,
) -> Result<(u64, u64, u64), StepGraphError> {
    let projection = StorageProjection::default();
    let buffers = routed_buffers(&projection, plan, activation, hidden, row_class)
        .map_err(StepGraphError::DispatchFailed)?;
    let (mut routes, mut group, mut products) = (0u64, 0u64, 0u64);
    let bytes = |view: Option<ProjectedView>| view.map_or(0, |v| v.bytes);
    for table in buffers.into_values() {
        let mut choices = table.normalized.bytes
            + table.routes.bytes
            + table.scores.bytes
            + table.coefficient.bytes
            + bytes(table.local)
            + bytes(table.sources);
        let mut output = bytes(table.expert_product)
            + bytes(table.shared_product)
            + bytes(table.latent_input)
            + bytes(table.latent_zero)
            + bytes(table.latent_sum)
            + bytes(table.rotated_input)
            + bytes(table.rotated_product)
            + bytes(table.published)
            + bytes(table.normalized_output);
        if let Some(site) = table.site {
            choices +=
                site.rows.bytes + site.assignments.bytes + site.routes.bytes + site.scores.bytes;
            output += site.output.bytes + bytes(site.published);
        }
        if let Some(pre) = table.prefill {
            group = group.max(
                pre.counts.bytes
                    + pre.order.bytes
                    + pre.inverse.bytes
                    + pre.blocks.bytes
                    + pre.used.bytes
                    + pre.placement.bytes,
            );
            output += pre.expert_output.bytes;
        }
        routes = routes.max(choices);
        products = products.max(output);
    }
    Ok((routes, group, products))
}

pub(super) fn scratch<L: BufferLayout>(
    layout: &L,
    decoder: &Decoder,
    plan: &TargetProgramPlan,
    row_class: RowClass,
    elided: &ElidedScratchSet,
    has_indirect_embedding: bool,
    readout: ReadoutSlots,
) -> Result<StepScratchBuffers<L::Buffer, L::Owner>, L::Error> {
    let rows = row_class.rows();
    let m = rows as u64;
    let h = decoder.hidden;
    let act_elem = match decoder.activation_dtype {
        ActivationDType::F16 => Element::f16(),
        ActivationDType::BF16 => Element::bf16(),
    };

    let embedded = layout
        .zeros(act_elem, &[m, h])
        .map_err(|e| e.allocating("embedded scratch"))?;
    let hidden_a = layout
        .zeros(Element::f32(), &[m, h])
        .map_err(|e| e.allocating("hidden_a scratch"))?;
    let hidden_b = layout
        .zeros(Element::f32(), &[m, h])
        .map_err(|e| e.allocating("hidden_b scratch"))?;
    let hidden_a_3d = hidden_a
        .reshape(&[m, 1, h])
        .map_err(|e| format!("reshape hidden_a_3d: {e}"))?;
    let hidden_b_3d = hidden_b
        .reshape(&[m, 1, h])
        .map_err(|e| format!("reshape hidden_b_3d: {e}"))?;
    let tail_proj_f32 = layout
        .zeros(Element::f32(), &[m, h])
        .map_err(|e| e.allocating("tail_proj_f32 scratch"))?;
    let tail_proj_3d = tail_proj_f32
        .reshape(&[m, 1, h])
        .map_err(|e| format!("reshape tail_proj_3d: {e}"))?;

    let mut short_conv = HashMap::new();
    let mut attention = HashMap::new();
    let mut attention_selection = HashMap::new();
    let picked = picked::layout(
        decoder, plan, row_class, act_elem,
        |elem, shape| layout.zeros(elem, shape), ScratchView::reshape,
    )?;
    let mut gated_delta = HashMap::new();
    let mut state_space = HashMap::new();
    let mut dense_inter = HashMap::new();
    let routed = routed_buffers(layout, plan, act_elem, h, row_class)?;
    let mut ngram = HashMap::new();
    let mut has_parallel = false;

    let streams = match &decoder.residual {
        ResidualForm::HyperConnections(hc) => {
            let s = hc.streams;
            let streams_a_2d = layout
                .zeros(Element::f32(), &[m, s * h])
                .map_err(|e| e.allocating("streams_a"))?;
            let streams_a_3d = streams_a_2d
                .reshape(&[m, s, h])
                .map_err(|e| format!("reshape streams_a_3d: {e}"))?;
            let streams_b_2d = layout
                .zeros(Element::f32(), &[m, s * h])
                .map_err(|e| e.allocating("streams_b"))?;
            let streams_b_3d = streams_b_2d
                .reshape(&[m, s, h])
                .map_err(|e| format!("reshape streams_b_3d: {e}"))?;
            let repeat_scales = layout.allocate(Initial::UnitScale, Element::f32(), &[s])?;
            let mix = match hc.mixing {
                HyperConnectionMixing::LowRankGated { rank } => StreamMixScratch::LowRank {
                    low: (!elided.contains(&ElidableWireTag::StreamMixLow))
                        .then(|| layout.zeros(act_elem, &[m, rank])).transpose()?,
                    inverse: (!elided.contains(&ElidableWireTag::StreamMixInverse))
                        .then(|| layout.zeros(Element::f32(), &[m, s])).transpose()?,
                },
                HyperConnectionMixing::Sinkhorn { input, .. } => StreamMixScratch::Sinkhorn {
                    comb: layout.zeros(Element::f32(), &[m, s, s])?,
                    carried: match input {
                        magnitude_family_contracts::SinkhornInput::OwnSite => None,
                        magnitude_family_contracts::SinkhornInput::PreviousSite => Some(CarriedStreams {
                            initial: layout.allocate(Initial::FirstStream, Element::f32(), &[m, s])?,
                            a: layout.zeros(Element::f32(), &[m, s])?,
                            b: layout.zeros(Element::f32(), &[m, s])?,
                        }),
                    },
                },
            };
            let inject = layout
                .zeros(Element::f32(), &[m, s])
                .map_err(|e| e.allocating("stream inject"))?;
            let mixer_proj_f32 = layout
                .zeros(Element::f32(), &[m, h])
                .map_err(|e| e.allocating("stream mixer_proj_f32"))?;
            let mixer_proj_3d = mixer_proj_f32
                .reshape(&[m, 1, h])
                .map_err(|e| format!("reshape stream mixer_proj_3d: {e}"))?;
            Some(StreamsScratch {
                streams_a_2d,
                streams_a_3d,
                streams_b_3d,
                repeat_scales,
                mix,
                inject,
                mixer_proj_f32,
                mixer_proj_3d,
            })
        }
        _ => None,
    };

    for block in plan.blocks() {
        match block.mixer() {
            MixerProgramSlot::ShortConv(binding) => {
                let ch = binding.shape.channels;
                if !short_conv.contains_key(&ch) {
                    let proj = if elided.contains(&ElidableWireTag::ShortConvProj { channels: ch }) {
                        None
                    } else {
                        Some(
                            layout
                                .zeros(Element::f32(), &[m, 2 * ch])
                                .map_err(|e| e.allocating("short_conv proj"))?,
                        )
                    };
                    let out_2d = layout
                        .zeros(act_elem, &[m, ch])
                        .map_err(|e| e.allocating("short_conv out"))?;
                    let out_3d = out_2d
                        .reshape(&[m, 1, ch])
                        .map_err(|e| format!("reshape short_conv out_3d: {e}"))?;
                    short_conv.insert(
                        ch,
                        ShortConvScratch {
                            proj,
                            out_2d,
                            out_3d,
                        },
                    );
                }
            }
            MixerProgramSlot::Attention(binding) => {
                let kv = binding.shape.widths.kv_heads;
                let g = binding.shape.widths.group;
                let w = binding.shape.widths.width;
                let interleaved = matches!(binding.shape.form.gate, GateSpec::Interleaved);
                let sep_gw = separate_gate_width(binding.shape.form.gate, w);
                let key = AttentionScratchKey::new(&binding);
                if !attention.contains_key(&key) {
                    let q_heads = kv * g;
                    let q_head_w = if interleaved { 2 * w } else { w };
                    let q_cols = q_heads * q_head_w;
                    let kv_cols = kv * w;
                    let staging = compiled_ops::AttentionStaging::allocate(&binding, |element, width| {
                        layout.zeros(element, &[m, width])
                    })?;
                    let q_2d = match staging.attended_query {
                        Some(q) => q,
                        None => layout.zeros(act_elem, &[m, q_cols])?,
                    };
                    let q_4d = q_2d
                        .reshape(&[m, kv, g, q_head_w])
                        .map_err(|e| format!("reshape attn q_4d: {e}"))?;
                    let k_2d = layout
                        .zeros(act_elem, &[m, kv_cols])
                        .map_err(|e| e.allocating("attn k"))?;
                    let k_3d = k_2d
                        .reshape(&[m, kv, w])
                        .map_err(|e| format!("reshape attn k_3d: {e}"))?;
                    let v_2d = layout
                        .zeros(act_elem, &[m, kv_cols])
                        .map_err(|e| e.allocating("attn v"))?;
                    let v_3d = v_2d
                        .reshape(&[m, kv, w])
                        .map_err(|e| format!("reshape attn v_3d: {e}"))?;
                    let (gate_2d, gate_4d) = if let Some(u) = sep_gw {
                        let g2 = layout
                            .zeros(act_elem, &[m, q_heads * u])
                            .map_err(|e| e.allocating("attn gate"))?;
                        let g4 = g2
                            .reshape(&[m, kv, g, u])
                            .map_err(|e| format!("reshape attn gate_4d: {e}"))?;
                        (Some(g2), Some(g4))
                    } else {
                        (None, None)
                    };
                    let attended_4d = layout
                        .zeros(act_elem, &[m, kv, g, w])
                        .map_err(|e| e.allocating("attn out"))?;
                    let (groups, width) = binding.output_input();
                    let output_input = staging.grouped_output.as_ref().unwrap_or(&attended_4d)
                        .reshape(&[m, groups, width])
                        .map_err(|e| format!("reshape attention output input: {e}"))?;
                    let output_input_flat = output_input
                        .reshape(&[m, 1, groups * width])
                        .map_err(|e| format!("flatten attention output input: {e}"))?;
                    attention.insert(
                        key,
                        AttentionScratch {
                            rank: staging.rank,
                            projected: staging.projected,
                            q_2d,
                            q_4d,
                            k_2d,
                            k_3d,
                            v_2d,
                            v_3d,
                            gate_2d,
                            gate_4d,
                            attended_4d,
                            output_input,
                            output_input_flat,
                            unit_value_norm: None,
                        },
                    );
                }
                if binding.shape.form.value_norm {
                    let entry = attention.get_mut(&key).expect("inserted above");
                    if entry.unit_value_norm.is_none() {
                        entry.unit_value_norm =
                            Some(layout.allocate(Initial::UnitScale, Element::f32(), &[w])?);
                    }
                }
                if let Some(sel) = binding.selection {
                    let sel_key = sel.scratch_key();
                    if !attention_selection.contains_key(&sel_key) {
                        let (ih, iw, top, words) = sel_key;
                        let n_scores = words * 32;
                        let indexer_q_2d = layout
                            .zeros(act_elem, &[m, ih * iw])
                            .map_err(|e| e.allocating("indexer_q_2d"))?;
                        let indexer_q_3d = indexer_q_2d
                            .reshape(&[m, ih, iw])
                            .map_err(|e| format!("reshape indexer_q_3d: {e}"))?;
                        let indexer_k_2d = layout
                            .zeros(Element::f32(), &[m, iw])
                            .map_err(|e| e.allocating("indexer_k_2d"))?;
                        let latent = layout
                            .zeros(Element::f32(), &[m, iw])
                            .map_err(|e| e.allocating("indexer latent"))?;
                        let latent_rows = layout
                            .zeros(Element::i32(), &[m])
                            .map_err(|e| e.allocating("indexer latent_rows"))?;
                        let latent_coordinates = layout
                            .zeros(Element::i32(), &[m, 4])
                            .map_err(|e| e.allocating("indexer latent_coords"))?;
                        let scores = layout
                            .zeros(Element::f32(), &[m, n_scores])
                            .map_err(|e| e.allocating("indexer scores"))?;
                        let picks = layout
                            .zeros(Element::i32(), &[m, top])
                            .map_err(|e| e.allocating("indexer picks"))?;
                        let bitmap = layout
                            .zeros(Element::u32(), &[m, words])
                            .map_err(|e| e.allocating("indexer bitmap"))?;
                        let units = layout
                            .zeros(Element::i32(), &[m, top + 1])
                            .map_err(|e| e.allocating("indexer units"))?;
                        attention_selection.insert(
                            sel_key,
                            AttentionSelectionScratch {
                                indexer_q_2d,
                                indexer_q_3d,
                                indexer_k_2d,
                                auxiliary: Default::default(),
                                latent,
                                latent_rows,
                                latent_coordinates,
                                scores,
                                picks,
                                bitmap,
                                units,
                            },
                        );
                    }
                    attention_selection
                        .get_mut(&sel_key)
                        .expect("allocated indexer shape")
                        .auxiliary
                        .reserve(&sel, act_elem, |elem, width| layout.zeros(elem, &[m, width]))?;
                }
            }
            MixerProgramSlot::Recurrent(binding) => {
                let key = DeltaShape::from(binding);
                if !gated_delta.contains_key(&key) {
                    let DeltaShape { nk, nv, width: w, ranks } = key;
                    let proj = match ranks {
                        Some([gate, alpha]) => DeltaProjection::PerChannel {
                            qkv: layout.zeros(act_elem, &[m, (2 * nk + nv) * w])?,
                            gate_rank: layout.zeros(act_elem, &[m, gate])?,
                            alpha_rank: layout.zeros(act_elem, &[m, alpha])?,
                            beta: layout.zeros(act_elem, &[m, nv])?,
                            gate: layout.zeros(act_elem, &[m, nv, w])?,
                            decay: layout.zeros(act_elem, &[m, nv, w])?,
                        },
                        None => {
                            let tag = ElidableWireTag::GatedDeltaProj { nk, nv, width: w };
                            DeltaProjection::Packed((!elided.contains(&tag))
                                .then(|| layout.zeros(act_elem, &[m, key.projected_cols()]))
                                .transpose()?)
                        }
                    };
                    let out_3d = layout
                        .zeros(act_elem, &[m, nv, w])
                        .map_err(|e| e.allocating("gated_delta out"))?;
                    let out_1_3d = out_3d
                        .reshape(&[m, 1, nv * w])
                        .map_err(|e| format!("reshape gated_delta out_1_3d: {e}"))?;
                    gated_delta.insert(
                        key,
                        GatedDeltaScratch {
                            proj,
                            out_3d,
                            out_1_3d,
                        },
                    );
                }
            }
            MixerProgramSlot::StateSpace(binding) => {
                let s = &binding.shape;
                let key = (s.heads, s.head_width, s.groups, s.state);
                if !state_space.contains_key(&key) {
                    let proj_cols = s.projection_width();
                    let proj = layout
                        .zeros(act_elem, &[m, proj_cols])
                        .map_err(|e| e.allocating("state_space proj"))?;
                    let mixed_3d = layout
                        .zeros(act_elem, &[m, s.heads, s.head_width])
                        .map_err(|e| e.allocating("state_space mixed"))?;
                    let gated_3d = layout
                        .zeros(act_elem, &[m, s.heads, s.head_width])
                        .map_err(|e| e.allocating("state_space gated"))?;
                    let gated_1_3d = gated_3d
                        .reshape(&[m, 1, s.inner()])
                        .map_err(|e| format!("reshape state_space gated_1_3d: {e}"))?;
                    state_space.insert(
                        key,
                        StateSpaceScratch {
                            proj,
                            mixed_3d,
                            gated_3d,
                            gated_1_3d,
                        },
                    );
                }
            }
        }

        let dense_width = match block.feed_forward() {
            Some(FeedForwardProgramSlot::Dense(binding)) => Some(binding.features),
            Some(FeedForwardProgramSlot::Parallel(binding)) => {
                has_parallel = true;
                Some(binding.dense.features)
            }
            _ => None,
        };
        if let Some(width) = dense_width {
            if let std::collections::hash_map::Entry::Vacant(slot) = dense_inter.entry(width) {
                let inter_2d = (!elided.contains(&ElidableWireTag::DenseInter { features: width }))
                    .then(|| layout.zeros(act_elem, &[m, width]))
                    .transpose()?;
                let inter_3d = inter_2d
                    .as_ref()
                    .map(|t| t.reshape(&[m, 1, width]))
                    .transpose()?;
                slot.insert(DenseScratch { inter_2d, inter_3d });
            }
        }
        if let Some(ng) = block.ngram() {
            let heads = ng.rule.context * ng.rule.heads_per_order;
            let key = (heads, ng.width, ng.streams, ng.hidden);
            if !ngram.contains_key(&key) {
                let embed = heads * ng.width;
                let rows_2d = layout
                    .zeros(Element::i32(), &[m, heads])
                    .map_err(|e| e.allocating("ngram rows"))?;
                let rows_1d = rows_2d
                    .reshape(&[m * heads])
                    .map_err(|e| format!("reshape ngram rows_1d: {e}"))?;
                let gathered_2d = layout
                    .zeros(act_elem, &[m * heads, ng.width])
                    .map_err(|e| e.allocating("ngram gathered"))?;
                let gathered_3d = gathered_2d
                    .reshape(&[m, 1, embed])
                    .map_err(|e| format!("reshape ngram gathered_3d: {e}"))?;
                let key_3d = layout
                    .zeros(Element::f32(), &[m, 1, ng.streams * ng.hidden])
                    .map_err(|e| e.allocating("ngram key"))?;
                let key_s_3d = key_3d
                    .reshape(&[m, ng.streams, ng.hidden])
                    .map_err(|e| format!("reshape ngram key_s_3d: {e}"))?;
                let value_3d = layout
                    .zeros(Element::f32(), &[m, 1, ng.hidden])
                    .map_err(|e| e.allocating("ngram value"))?;
                let value_2d = value_3d
                    .reshape(&[m, ng.hidden])
                    .map_err(|e| format!("reshape ngram value_2d: {e}"))?;
                let scales = if elided.contains(&ElidableWireTag::NGramScales {
                    heads, width: ng.width, streams: ng.streams, hidden: ng.hidden,
                }) {
                    None
                } else {
                    Some(
                        layout
                            .zeros(Element::f32(), &[m, 2 * ng.streams])
                            .map_err(|e| e.allocating("ngram scales"))?,
                    )
                };
                ngram.insert(
                    key,
                    NGramScratch {
                        rows_2d,
                        rows_1d,
                        gathered_2d,
                        gathered_3d,
                        key_3d,
                        key_s_3d,
                        value_3d,
                        value_2d,
                        scales,
                    },
                );
            }
        }
    }

    let tokens = layout
        .upload(Element::i32(), &[m])
        .map_err(|e| e.allocating("tokens upload"))?;
    let embedding_tokens = if has_indirect_embedding {
        Some(
            layout
                .upload(Element::i32(), &[m])
                .map_err(|e| e.allocating("embedding_tokens upload"))?,
        )
    } else {
        None
    };
    let coordinates = layout
        .upload(Element::i32(), &[m, 4])
        .map_err(|e| e.allocating("coordinates upload"))?;
    let media_mask = if plan.has_media_mask() {
        Some(
            layout
                .allocate(Initial::UploadZero, Element::i32(), &[m])
                .map_err(|e| e.allocating("media_mask upload"))?,
        )
    } else {
        None
    };
    let identity_rows = layout.allocate(Initial::IdentityRows, Element::u32(), &[m])?;
    let out_rows = Metadata::Rows.declare(layout, readout.rows)?;
    let feature_rows = (readout.feature_rows > 0)
        .then(|| Metadata::Rows.declare(layout, readout.feature_rows))
        .transpose()?;
    let draws = Metadata::Draws.declare(layout, readout.draws)?;
    let temperature = Metadata::Temperature.declare(layout, readout.temperature)?;
    let dummy_features = layout
        .zeros(act_elem, &[1, 1])
        .map_err(|e| e.allocating("dummy_features"))?;

    let (parallel_dense_out, parallel_routed_out) = if has_parallel {
        let output = || layout.zeros(Element::f32(), &[m, h]);
        (Some(output()?), Some(output()?))
    } else {
        (None, None)
    };

    let needs_zero = matches!(decoder.residual, ResidualForm::BlockAttention { .. })
        || has_parallel
        || plan.shard().is_some()
        || plan
            .blocks()
            .iter()
            .any(|block| {
                super::super::builder::separate_ffn_join(plan, block)
                    || matches!(
                        block.feed_forward(),
                        Some(FeedForwardProgramSlot::GeneralRouted(b)
                            | FeedForwardProgramSlot::Parallel(crate::ParallelBinding { routed: b, .. }))
                            if b.shared_output_norm.is_some()
                                || matches!(b.tail, SublayerTail::GatedPostNorm { .. })
                    )
            });
    let (zero_hidden, zero_hidden_3d) = if needs_zero {
        let z2 = layout
            .zeros(Element::f32(), &[m, h])
            .map_err(|e| e.allocating("zero residual"))?;
        let z3 = match (&decoder.residual, plan.shard()) {
            (ResidualForm::HyperConnections(hc), Some(_)) => layout
                .zeros(Element::f32(), &[m, hc.streams, h])
                .map_err(|e| e.allocating("zero stream residual"))?,
            _ => z2
                .reshape(&[m, 1, h])
                .map_err(|e| format!("reshape zero residual: {e}"))?,
        };
        (Some(z2), Some(z3))
    } else {
        (None, None)
    };

    let (
        per_layer_gathered,
        per_layer_proj_3d,
        per_layer_proj_mlp,
        per_layer_rows,
        per_layer_inter,
    ) = if let Some(ple) = plan.per_layer() {
        let l = ple.layers;
        let p = ple.width;
        let gathered = layout
            .zeros(ple.table, &[m, l, p])
            .map_err(|e| e.allocating("per_layer_gathered"))?;
        let proj_3d = layout
            .zeros(Element::f32(), &[m, 1, l * p])
            .map_err(|e| e.allocating("per_layer_proj_3d"))?;
        let proj_mlp = proj_3d
            .reshape(&[m, l, p])
            .map_err(|e| format!("reshape per_layer_proj_mlp: {e}"))?;
        let rows_buf = layout
            .zeros(Element::f32(), &[m, l, p])
            .map_err(|e| e.allocating("per_layer_rows"))?;
        let inter_buf = layout
            .zeros(act_elem, &[m, p])
            .map_err(|e| e.allocating("per_layer_inter"))?;
        (
            Some(gathered),
            Some(proj_3d),
            Some(proj_mlp),
            Some(rows_buf),
            Some(inter_buf),
        )
    } else {
        (None, None, None, None, None)
    };

    let block_recurrent_slots = block_recurrent_slots(decoder);

    Ok(StepScratchBuffers {
        initial_storage: Vec::new(),
        charges: layout.owner(),
        capacity_rows: rows,
        rows,
        backing: None,
        embedded,
        conditioning: Vec::new(),
        router_probes: Vec::new(),
        hidden_a,
        hidden_b,
        hidden_a_3d,
        hidden_b_3d,
        tail_proj_f32,
        tail_proj_3d,
        short_conv,
        attention,
        attention_selection,
        picked,
        gated_delta,
        state_space,
        dense_inter,
        routed,
        parallel_dense_out,
        parallel_routed_out,
        zero_hidden,
        zero_hidden_3d,
        per_layer_gathered,
        per_layer_proj_3d,
        per_layer_proj_mlp,
        per_layer_rows,
        per_layer_inter,
        ngram,
        streams,
        block_attention: block_attention::allocate(layout, decoder, m)?,
        block_recurrent_slots,
        tokens,
        device_selected_tokens: None,
        embedding_tokens,
        coordinates,
        media_mask,
        identity_rows,
        out_rows,
        out_rows_len: readout.rows,
        feature_rows,
        feature_rows_len: readout.feature_rows,
        select_rows: None,
        select_rows_len: 0,
        draws,
        draws_len: readout.draws,
        temperature,
        temperature_len: readout.temperature,
        mask: None,
        mask_rows_cap: 0,
        mask_words_cap: 0,
        shaping_params: None,
        shaping_params_len: 0,
        shaping_history: None,
        shaping_history_len: 0,
        selection_logits: None,
        selection_logits_rows: 0,
        progressive: None,
        dummy_features,
        history_domains: Vec::new(),
        recurrent: None,
        staging: HostStagingBuffers::default(),
    })
}

/// Three buffers exist from the first allocation and grow on first use.
pub(super) struct ReadoutSlots {
    pub(super) rows: usize,
    pub(super) feature_rows: usize,
    pub(super) draws: usize,
    pub(super) temperature: usize,
}

impl ReadoutSlots {
    pub(super) const INITIAL: Self = Self {
        rows: 1,
        feature_rows: 0,
        draws: 1,
        temperature: 1,
    };
}

/// Row-dependent uploads and selection temporaries. All sites, including
/// lazy replacement on a shape change, use the same element and row width.
#[derive(Clone, Copy)]
pub(super) enum Metadata {
    Rows,
    Draws,
    Temperature,
    Mask(u64),
    SelectRows,
    ShapingParameters,
    ShapingHistory,
    SelectionLogits(u64),
}

impl Metadata {
    fn shape(self, rows: usize) -> (Element, [u64; 2], usize, Initial) {
        let (element, width, init) = match self {
            Self::Rows | Self::SelectRows => (Element::u32(), None, Initial::Upload),
            Self::Draws => (Element::u32(), Some(6), Initial::Upload),
            Self::Temperature => (Element::f32(), None, Initial::Temperature),
            Self::Mask(words) => (Element::u32(), Some(words), Initial::Zero),
            Self::ShapingParameters => {
                (Element::f32(), Some(SHAPING_WIDTH as u64), Initial::Upload)
            }
            Self::ShapingHistory => (Element::i32(), Some(HISTORY_WIDTH as u64), Initial::Zero),
            Self::SelectionLogits(vocab) => (Element::f32(), Some(vocab), Initial::Zero),
        };
        (
            element,
            [rows as u64, width.unwrap_or(1)],
            1 + usize::from(width.is_some()),
            init,
        )
    }

    pub(super) fn declare<L: BufferLayout>(
        self,
        layout: &L,
        rows: usize,
    ) -> Result<L::Buffer, L::Error> {
        let (element, shape, rank, init) = self.shape(rows);
        layout.allocate(init, element, &shape[..rank])
    }

    pub(super) fn write(
        self,
        charges: &Charges,
        rows: usize,
        bytes: &[u8],
    ) -> Result<Tensor, seismic::TensorError> {
        let (element, shape, rank, init) = self.shape(rows);
        match init {
            Initial::Upload | Initial::Temperature => {
                upload_from_host(charges, element, &shape[..rank], bytes)
            }
            _ => Tensor::from_host(charges, element, &shape[..rank], bytes),
        }
    }
}

pub(super) struct HistoryBacking<T> {
    pub visible: T,
    pub fresh: T,
    pub destinations: T,
    pub complete: T,
    pub unit_ranges: T,
}

pub(super) fn visible<L: BufferLayout>(
    layout: &L,
    rows: u64,
    segments: usize,
) -> Result<L::Buffer, L::Error> {
    layout.upload(Element::u64(), &[rows, segments as u64])
}

pub(super) fn history<L: BufferLayout>(
    layout: &L,
    rows: u64,
    segments: usize,
) -> Result<HistoryBacking<L::Buffer>, L::Error> {
    Ok(HistoryBacking {
        visible: visible(layout, rows, segments)?,
        fresh: layout.upload(Element::u64(), &[rows])?,
        destinations: layout.upload(Element::i32(), &[rows])?,
        complete: layout.upload(Element::u32(), &[rows])?,
        unit_ranges: layout.upload(Element::u64(), &[rows, 1])?,
    })
}

pub(super) fn recurrent<L: BufferLayout>(
    layout: &L,
    slots: usize,
) -> Result<RecurrentUploadScratch<L::Buffer>, L::Error> {
    let shape = &[slots as u64];
    Ok(RecurrentUploadScratch {
        slots,
        segments: layout.upload(Element::u64(), shape)?,
        stop: layout.upload(Element::u32(), shape)?,
        previous_bank: layout.upload(Element::u32(), shape)?,
        previous_tape: layout.upload(Element::u32(), shape)?,
        following_bank: layout.upload(Element::u32(), shape)?,
    })
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TargetStorage {
    pub(crate) activation: ClaimDemand,
    pub(crate) output: ClaimDemand,
    pub(crate) largest_allocation: u64,
}

/// Upper bounds on readout logit rows, feature rows, and selected rows for
/// this launch class. Device-only fixtures have no service limits and admit all
/// rows.
pub(in crate::programs::decoder) fn readout_rows(
    state: Option<&crate::StateResourcePlan>,
    row_class: RowClass,
    demand: Demand,
) -> (usize, usize, usize) {
    let limits = state.map(crate::StateResourcePlan::limits);
    let rows = row_class.rows();
    let selected = if demand.contains(Demand::SELECT) {
        limits.map_or(rows, |l| rows.min(l.max_selected_rows))
    } else {
        0
    };
    let exported = if demand.contains(Demand::LOGITS) {
        limits.map_or(rows, |l| rows.min(l.exported_logits_rows))
    } else {
        0
    };
    let features = if demand.computes_features() { rows } else { 0 };
    // Packed logit/selection rows stay bounded by selected + exported;
    // feature rows are tracked independently so all-row features never inflate
    // logit allocation when only last-row logits are requested.
    let out = if demand.computes_logits() || demand.contains(Demand::SELECT) {
        rows.min(selected.saturating_add(exported))
    } else {
        features
    };
    (out, features, selected)
}

/// Peak backing bytes for one unelided row-plan activation and one independent
/// output lease. Device slots, uploads and output leases have separate lifetimes.
/// A live quote rounds each device allocation before summing. Offline
/// admission applies the executor allocation model at its own boundary.
pub(crate) fn target_plan_storage(
    decoder: &Decoder,
    plan: &TargetProgramPlan,
    state: &crate::StateResourcePlan,
    row_class: RowClass,
    demand: Demand,
    streamed_embedding: bool,
    device: Option<&seismic::Device>,
) -> Result<TargetStorage, String> {
    let limits = state.limits();
    let rows = row_class.rows();
    let (out, features, selected) = readout_rows(Some(state), row_class, demand);
    let selection = SelectionMode::default_for(plan, row_class, demand);
    let store = state.target_state();
    let base = StorageProjection(Default::default(), device);
    scratch(
        &base,
        decoder,
        plan,
        row_class,
        &ElidedScratchSet::default(),
        streamed_embedding,
        ReadoutSlots {
            rows: out.max(1),
            feature_rows: features,
            draws: if selection.samples() {
                selected.max(1)
            } else {
                1
            },
            temperature: 1,
        },
    )?;
    for _ in &store.history {
        history(&base, rows as u64, row_class.segments())?;
    }
    if !store.recurrent_components.is_empty() {
        recurrent(&base, rows.min(limits.max_launch_slots))?;
    }

    let mut storage = base.0.get();
    if selected > 0 && selection.samples() {
        // Every selection mode may use a mask. Shaped and certified plans
        // never share a step, so their temporary requirements compete by max.
        Metadata::Mask(decoder.vocabulary.div_ceil(32)).declare(&base, selected)?;
        let shaped = StorageProjection(std::cell::Cell::new(base.0.get()), device);
        for port in [
            Metadata::SelectRows,
            Metadata::ShapingParameters,
            Metadata::ShapingHistory,
            Metadata::SelectionLogits(decoder.vocabulary),
        ] {
            port.declare(&shaped, selected)?;
        }
        storage = shaped.0.get();
        let certified_rows = selected.min(MAX_CERTIFIED_ROWS);
        let class = RowClass::from_shape(certified_rows, row_class.segments());
        if SelectionMode::default_for(plan, class, demand).uses_certified_head() {
            progressive(&base, decoder, certified_rows)?;
            // The temperature column grows from its single initial value.
            if certified_rows > 1 {
                Metadata::Temperature.declare(&base, certified_rows - 1)?;
            }
            storage = storage.most(base.0.get());
        }
    }

    let lease = StorageProjection(Default::default(), device);
    outputs(&lease, decoder, plan, demand, selection, out, features, selected, rows)?;
    let held = lease.0.get();
    storage
        .claim
        .checked_plus(held.claim)
        .and_then(ClaimDemand::checked_bytes)
        .ok_or("decoder storage size overflows")?;
    Ok(TargetStorage {
        activation: storage.claim,
        output: held.claim,
        largest_allocation: storage.largest.max(held.largest),
    })
}

/// While instantiating a slot, observe each allocation once. Reshaping and
/// slicing bypass allocation, so the observations cover the actual backings
/// even when a launch uses a shorter leading view.
pub(super) struct Tracked<'a> {
    charges: &'a Charges,
    allocated: std::cell::RefCell<Vec<seismic::TensorStorageObserver>>,
}

impl<'a> Tracked<'a> {
    pub(super) fn new(charges: &'a Charges) -> Self {
        Self {
            charges,
            allocated: Default::default(),
        }
    }

    pub(super) fn into_storage(self) -> Vec<seismic::TensorStorageObserver> {
        self.allocated.into_inner()
    }
}

impl BufferLayout for Tracked<'_> {
    type Buffer = Tensor;
    type Error = StorageFailure;
    type Owner = Charges;
    fn owner(&self) -> Charges {
        self.charges.share()
    }
    fn allocate(&self, init: Initial, element: Element, shape: &[u64]) -> Result<Tensor, StorageFailure> {
        let tensor = self.charges.allocate(init, element, shape)?;
        self.allocated.borrow_mut().push(tensor.observe_storage());
        Ok(tensor)
    }
}

/// Temporary weak observations taken under the generation's runtime lock.
/// No tensor or generation remains pinned while checking what actually died.
#[derive(Default)]
pub(in crate::programs::decoder) struct AllocationSnapshot {
    observed: HashMap<u64, (u64, seismic::TensorStorageObserver)>,
}

impl AllocationSnapshot {
    fn observe(&mut self, handle: seismic::TensorStorageObserver) {
        if let Some(bytes) = handle.charged_bytes() {
            self.observed
                .entry(handle.identity())
                .or_insert((bytes, handle));
        }
    }

    fn tensor(&mut self, tensor: &Tensor) {
        self.observe(tensor.observe_storage());
    }

    pub(in crate::programs::decoder) fn activation(&mut self, buffers: &StepScratchBuffers) {
        for observed in &buffers.initial_storage {
            self.observe(observed.clone());
        }
        for probe in &buffers.router_probes {
            for tensor in probe.tensors() {
                self.tensor(tensor);
            }
        }
        // The uploads below can appear, grow or be replaced on demand.
        // Incoming device-selected token leases belong to the prior step.
        for tensor in [
            Some(&buffers.out_rows),
            buffers.feature_rows.as_ref(),
            Some(&buffers.draws),
            Some(&buffers.temperature),
            buffers.mask.as_ref(),
            buffers.shaping_params.as_ref(),
            buffers.shaping_history.as_ref(),
            buffers.select_rows.as_ref(),
            buffers.selection_logits.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            self.tensor(tensor);
        }
        for domain in &buffers.history_domains {
            for tensor in [
                &domain.visible_cap,
                &domain.fresh_cap,
                &domain.destinations_cap,
                &domain.complete_cap,
                &domain.unit_ranges_cap,
            ] {
                self.tensor(tensor);
            }
        }
        if let Some(rec) = &buffers.recurrent {
            for tensor in [
                &rec.segments,
                &rec.stop,
                &rec.previous_bank,
                &rec.previous_tape,
                &rec.following_bank,
            ] {
                self.tensor(tensor);
            }
        }
        if let Some(head) = &buffers.progressive {
            for tensor in [
                &head.features,
                &head.coarse,
                &head.fine,
                &head.threshold_a,
                &head.threshold_b,
                &head.length,
            ] {
                self.tensor(tensor);
            }
        }
    }

    pub(in crate::programs::decoder) fn idle_outputs(&mut self, pool: &StepOutputPool) {
        for output in pool.idle.lock().expect("decoder output pool lock").iter() {
            for tensor in [
                &output.features,
                &output.logits,
                &output.sampled_tokens,
                &output.sampled_status,
                &output.selected_packed,
                &output.token_rows,
            ]
            .into_iter()
            .flatten()
            {
                self.tensor(tensor);
            }
        }
    }

    #[cfg(test)]
    pub(in crate::programs::decoder) fn held_bytes(&self) -> u64 {
        self.observed.values().map(|(bytes, _)| *bytes).sum()
    }

    pub(in crate::programs::decoder) fn released_bytes(self) -> u64 {
        self.observed
            .into_values()
            .filter_map(|(bytes, handle)| handle.charged_bytes().is_none().then_some(bytes))
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoder_storage_preserves_capacity_and_terminal_loss_through_plan_build() {
        use crate::{CapacityError, DeviceError, ResourceKind, SubmitError};
        use seismic::ExecutionError;

        for (failure, expected) in [
            (
                ExecutionError::AllocationFailed("unsized driver refusal".into()),
                SubmitError::Capacity(CapacityError::unspecified(ResourceKind::DeviceMemory)),
            ),
            (
                ExecutionError::AllocationCapacity { required: 8192u64.into(), available: 1024 },
                SubmitError::Capacity(CapacityError::new(ResourceKind::DeviceMemory, 8192, 1024)),
            ),
            (
                ExecutionError::DeviceLost("removed".into()),
                SubmitError::Device(DeviceError::Lost("removed".into())),
            ),
        ] {
            let failure = StorageFailure::from(seismic::TensorError::Execution(failure))
                .allocating("hidden_a scratch");
            let submitted = SubmitError::from(failure);
            assert_eq!(submitted, expected);
            let build = crate::programs::decoder::StepBuildError::Storage(submitted);
            assert_eq!(SubmitError::from(build), expected);
        }
    }

    #[test]
    fn output_ports_distinguish_residual_rows_from_selection_and_status_rows() {
        let declare = |selection, out_rows, feature_rows| {
            let mut ports = std::collections::HashMap::new();
            declare_outputs(
                (Element::f32(), 512), 31, Demand::FEATURES | Demand::SELECT, selection,
                out_rows, feature_rows, 5, 128, |name, _, element, shape| {
                    assert!(ports.insert(name, (element, shape.to_vec())).is_none());
                    Ok::<_, std::convert::Infallible>(())
                },
            ).unwrap();
            ports
        };
        let local = declare(SelectionMode::DirectUnshaped, 97, 97);
        assert_eq!(local["readout_features"], (Element::f32(), vec![97, 512]));
        assert_eq!(local["readout_logits"], (Element::f32(), vec![97, 31]));
        assert_eq!(local["sampled_tokens"], (Element::i32(), vec![5]));
        assert_eq!(local["sampled_status"], (Element::u32(), vec![5]));
        assert_eq!(local["readout_selected"], (Element::i32(), vec![5, 2]));
        assert_eq!(local["token_rows"], (Element::i32(), vec![128]));
        let decoupled = declare(SelectionMode::RankMax, 1, 97);
        assert_eq!(decoupled["readout_features"], (Element::f32(), vec![97, 512]));
        assert_eq!(decoupled["readout_logits"], (Element::f32(), vec![1, 31]));
        assert_eq!(decoupled["readout_selected"], (Element::u32(), vec![1, 2]));
        assert_eq!(decoupled.len(), 3);
    }

    #[test]
    fn projections_count_physical_backings_once_per_contract() {
        let layout = StorageProjection::default();
        let rows = layout.zeros(Element::f32(), &[4, 8]).unwrap();
        let streams = rows.reshape(&[4, 1, 8]).unwrap();
        assert_eq!(streams.bytes, rows.bytes);
        assert!(rows.reshape(&[4, 2, 8]).is_err());
        let uploads = history(&layout, 4, 3).unwrap();
        assert_eq!(uploads.visible.element, Element::u64());
        assert_eq!(uploads.destinations.element, Element::i32());
        assert_eq!(uploads.complete.element, Element::u32());
        layout.shared_zero(Element::u32(), &[4]).unwrap();
        let storage = layout.0.get();
        assert_eq!(storage.claim.device, 4 * 8 * 4);
        assert_eq!(storage.claim.upload, 4 * (3 * 8 + 8 + 4 + 4 + 8));
        assert_eq!(storage.claim.shared, 4 * 4);
        assert_eq!(storage.largest, rows.bytes);
    }

    #[test]
    fn routed_latent_products_match_decode_and_grouped_storage_claims() {
        let shape = RoutedScratchShape {
            experts: 8,
            selected: 2,
            features: 768,
            shared: 0,
            latent: Some(256),
            rotated: true,
            expert_norm: true,
            streamed: false,
        };
        let plain = RoutedScratchShape { latent: None, rotated: false, expert_norm: false, ..shape };
        for prefill in [false, true] {
            let layout = StorageProjection::default();
            let baseline = StorageProjection::default();
            let rows = if prefill { 37 } else { 1 };
            let m = rows as u64;
            let buffers = allocate_routed_scratch(
                &layout, Element::f16(), rows, 512, shape, false, prefill,
            ).unwrap();
            allocate_routed_scratch(
                &baseline, Element::f16(), rows, 512, plain, false, prefill,
            ).unwrap();
            assert_eq!(buffers.normalized.bytes, m * 512 * 2);
            assert_eq!(buffers.latent_zero.unwrap().bytes, m * 256 * 4);
            for slot in [buffers.latent_input, buffers.latent_sum, buffers.rotated_input] {
                assert_eq!(slot.unwrap().bytes, m * 256 * 2);
            }
            let mut added = m * 256 * (4 + 3 * 2);
            if prefill {
                let group = buffers.prefill.unwrap();
                let bytes = group.b_cap * ROUTED_TILE_ROWS * 256 * 2;
                // Two 256-wide group buffers occupy one plain 512-wide output.
                assert_eq!(group.expert_output.bytes, bytes);
                assert_eq!(buffers.normalized_output.unwrap().bytes, bytes);
                assert!(buffers.published.is_none() && buffers.rotated_product.is_none());
            } else {
                assert!(buffers.prefill.is_none() && buffers.normalized_output.is_none());
                assert_eq!(buffers.published.unwrap().bytes, m * 2 * 256 * 2);
                assert_eq!(buffers.rotated_product.unwrap().bytes, m * 2 * 768 * 2);
                added += m * 2 * (256 + 768) * 2;
            }
            let allocated = layout.0.get().claim;
            let reference = baseline.0.get().claim;
            assert_eq!(allocated.device, reference.device + added);
            assert_eq!(allocated.shared, reference.shared);
            assert_eq!(allocated.upload, reference.upload);
        }
    }

    #[test]
    fn routed_choices_keep_index_and_optional_index_semantics() {
        let shape = RoutedScratchShape {
            experts: 8,
            selected: 2,
            features: 16,
            shared: 0,
            latent: None,
            rotated: false,
            expert_norm: false,
            streamed: false,
        };
        let layout = StorageProjection::default();
        let decode =
            allocate_routed_scratch(&layout, Element::f16(), 1, 8, shape, true, false).unwrap();
        assert_eq!(decode.routes.element, Element::u32());
        assert_eq!(decode.local.unwrap().element, Element::u32());
        assert_eq!(decode.sources.unwrap().element, Element::i32());
        assert!(decode.prefill.is_none());

        let layout = StorageProjection::default();
        let prefill =
            allocate_routed_scratch(&layout, Element::f16(), 32, 8, shape, true, true).unwrap();
        assert_eq!(prefill.local.unwrap().element, Element::i32());
        let group = prefill.prefill.unwrap();
        assert_eq!(group.order.element, Element::i32());
        assert_eq!(group.inverse.element, Element::i32());
        assert_eq!(group.blocks.element, Element::u32());
        assert_eq!(group.placement.element, Element::i32());
        assert_eq!(
            group.expert_output.bytes,
            group.b_cap * ROUTED_TILE_ROWS * 8 * 2
        );
        assert_eq!(layout.0.get().largest, group.expert_output.bytes);
        assert_eq!(layout.0.get().claim.shared, 32 * 2 * 4);
    }
}
