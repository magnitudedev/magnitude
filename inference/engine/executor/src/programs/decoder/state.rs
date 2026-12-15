//! Zero-copy Seismic external buffer bindings for resident model weights
//! (`TargetWeights`) and live sequence state (`StateBindings`).
//!
//! Maps `ResidentTarget`, `StateResourcePlan`, `StateStore::history_planes()`,
//! and `StateStore::recurrent_arenas()` into typed buffer descriptors with
//! exact byte offsets, element representations, and disjoint `allocation_id`
//! namespaces (`0x0002_...` weights, `0x0003_...` KV history, `0x0004_...`
//! recurrent arenas) so `ComposedStepGraph` aliasing verification is
//! conflict-free by construction.

use std::collections::HashMap;
use std::sync::Arc;

use magnitude_family_contracts::{
    Decoder, EntryNorm, NGramHash, Operator, Pool, ProgressivePlane,
    ResidualForm, SublayerIndex, WeightKind, WeightRole, WeightScope,
};
use magnitude_state::{
    Codec, ComponentSpec, HistoryDomainId, LayerRef, PlaneBuffer, PlaneName, StateStore, VectorKind,
};
use seismic::{Charges, Element, Tensor};
use seismic::step::{decoder::TensorIdentity, ViewGeometryKey};

use crate::device_table::{DeviceTable, ResidentTable, TileRun, TileSource};
use crate::native::step::dense_geometry_key;
use crate::planning::{DirectoryForm, TableFlights};
use crate::stored_table::StoredTable;
use crate::{FlightDepth, ResidentOutput, ResidentTarget, ResidentWeight, StateResourcePlan};

/// Disjoint allocation-ID namespace bases for external bindings.
/// Scratch slots use `0x0001_0000_0000_0000` in [`super::builder`].
pub(crate) const WEIGHT_ALLOC_ID_BASE: u64 = 0x0002_0000_0000_0000;
pub(crate) const KV_PLANE_ALLOC_ID_BASE: u64 = 0x0003_0000_0000_0000;
pub(crate) const RECURRENT_ARENA_ALLOC_ID_BASE: u64 = 0x0004_0000_0000_0000;

/// Zero-copy typed external buffer binding backed by a resident
/// [`seismic::Tensor`] handle.
#[derive(Clone)]
pub struct BufferBinding {
    tensor: Tensor,
    byte_offset: u64,
    byte_len: u64,
    element: Element,
    extents: Vec<u64>,
    geometry: ViewGeometryKey,
}

impl std::fmt::Debug for BufferBinding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BufferBinding")
            .field("allocation_id", &self.geometry.allocation_id)
            .field("byte_offset", &self.byte_offset)
            .field("byte_len", &self.byte_len)
            .field("element", &self.element)
            .field("extents", &self.extents)
            .finish()
    }
}

impl BufferBinding {
    /// Wrap a full [`seismic::Tensor`] with zero copies.
    pub fn from_tensor(tensor: &Tensor, allocation_id: u64) -> Self {
        let element = tensor.element();
        let extents = tensor.extents().to_vec();
        let shape_usize: Vec<usize> = extents.iter().map(|&d| d as usize).collect();
        let byte_len = tensor.byte_len();
        let mut geometry = dense_geometry_key(allocation_id, element, &shape_usize);
        geometry.byte_len = byte_len;
        geometry.slab_lease = seismic::kernel::tensor_geometry(tensor).slab_lease;
        Self {
            tensor: tensor.clone(),
            byte_offset: 0,
            byte_len,
            element,
            extents,
            geometry,
        }
    }

    pub fn tensor(&self) -> &Tensor {
        &self.tensor
    }

    pub fn byte_offset(&self) -> u64 {
        self.byte_offset
    }

    pub fn byte_len(&self) -> u64 {
        self.byte_len
    }

    pub fn element(&self) -> Element {
        self.element
    }

    pub fn extents(&self) -> &[u64] {
        &self.extents
    }

    pub fn geometry(&self) -> &ViewGeometryKey {
        &self.geometry
    }
}

/// Zero-copy binding for one [`ResidentWeight`] including its optional
/// second-level accumulator `scale` and packing `bound`.
#[derive(Clone, Debug)]
pub struct WeightBinding {
    pub values: BufferBinding,
    pub scale: Option<BufferBinding>,
    pub bound: Option<BufferBinding>,
}

impl WeightBinding {
    pub fn from_resident(weight: &ResidentWeight, next_id: &mut u64) -> Self {
        let mut alloc_id = || {
            let id = *next_id;
            *next_id = next_id.checked_add(1).expect("weight allocation id overflow");
            id
        };
        let values = BufferBinding::from_tensor(weight.tensor(), alloc_id());
        let scale = weight
            .scale()
            .map(|t| BufferBinding::from_tensor(t, alloc_id()));
        let bound = weight
            .bound()
            .map(|t| BufferBinding::from_tensor(t, alloc_id()));
        Self {
            values,
            scale,
            bound,
        }
    }

    pub fn from_tensors(
        values: &Tensor,
        scale: Option<&Tensor>,
        bound: Option<&Tensor>,
        next_id: &mut u64,
    ) -> Self {
        let mut alloc_id = || {
            let id = *next_id;
            *next_id = next_id.checked_add(1).expect("weight allocation id overflow");
            id
        };
        Self {
            values: BufferBinding::from_tensor(values, alloc_id()),
            scale: scale.map(|t| BufferBinding::from_tensor(t, alloc_id())),
            bound: bound.map(|t| BufferBinding::from_tensor(t, alloc_id())),
        }
    }

    /// Total physical bytes owned by this weight binding (values + scale + bound).
    pub fn total_bytes(&self) -> u64 {
        self.values
            .byte_len()
            .saturating_add(self.scale.as_ref().map_or(0, BufferBinding::byte_len))
            .saturating_add(self.bound.as_ref().map_or(0, BufferBinding::byte_len))
    }
}

/// Vocabulary readout projection weights in zero-copy form.
#[derive(Clone, Debug)]
pub enum OutputWeights {
    Packed(WeightBinding),
    Progressive {
        top: WeightBinding,
        next: WeightBinding,
        rest: WeightBinding,
        scales: WeightBinding,
        radius: WeightBinding,
    },
}

/// Per-block role index into [`TargetWeights::sublayers`].
#[derive(Clone, Debug)]
pub struct BlockWeightIndex {
    pub block: usize,
    pub roles: Vec<WeightRole>,
}

/// Embedding table residency mode for [`TargetWeights`].
///
/// Holds either a whole resident embedding table (`Whole`, where token IDs
/// index directly into `weights.embedding.values`) or a streamed
/// [`DeviceTable`] whose [`Self::resolve_slots`] streams absent rows into
/// physical device slots and maps logical token IDs to slot indices in
/// `0..table_rows`.
///
/// `ResidentTable::Stored` is rejected fail-closed at construction because
/// `StoredTable` is n-gram-only and not supported for token embeddings.
#[derive(Clone)]
pub enum EmbeddingTable {
    Whole,
    Streamed(Arc<DeviceTable>),
}

impl std::fmt::Debug for EmbeddingTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let kind = match self {
            Self::Whole => "Whole",
            Self::Streamed(_) => "Streamed",
        };
        f.debug_tuple("EmbeddingTable").field(&kind).finish()
    }
}

impl EmbeddingTable {
    /// Whole resident table: token IDs index directly into `embedding.values`.
    pub fn whole() -> Self {
        Self::Whole
    }

    pub(crate) fn from_resident(table: &ResidentTable) -> Result<Self, String> {
        match table {
            ResidentTable::Whole => Ok(Self::Whole),
            ResidentTable::Streamed(table) => Ok(Self::Streamed(Arc::clone(table))),
            ResidentTable::Stored(_) => Err(
                "target fail-closed: StoredTable embedding is unsupported (only Whole and Streamed DeviceTable embeddings are supported)"
                    .into(),
            ),
        }
    }

    /// Whether token IDs must be resolved through [`Self::resolve_slots`] into
    /// physical device slots before `embedding_rows`.
    pub fn is_streamed(&self) -> bool {
        matches!(self, Self::Streamed(_))
    }

    /// Resolve logical token IDs (`-1` = absent) into physical slot indices,
    /// streaming any absent rows into device slots ahead of the next step.
    pub(crate) fn resolve_slots(&self, rows: &[i32]) -> Result<Vec<i32>, String> {
        match self {
            Self::Whole => Ok(rows.to_vec()),
            Self::Streamed(table) => ResidentTable::streamed(Arc::clone(table)).indices(rows),
        }
    }

    /// Construct a streamed [`DeviceTable`] backed by an in-memory host byte
    /// table for unit tests exercising indirect `embedding_rows` execution.
    #[doc(hidden)]
    pub fn from_host_rows_streamed(
        charges: &Charges,
        element: Element,
        rows: u64,
        width: u64,
        slots: u64,
        host_table_bytes: Arc<[u8]>,
        next_id: &mut u64,
    ) -> Result<(WeightBinding, Self), String> {
        let elem_bytes = element
            .dtype()
            .ok_or_else(|| "from_host_rows_streamed requires a dense element".to_string())?
            .bytes();
        let row_bytes = usize::try_from(width)
            .map_err(|_| "width overflow".to_string())?
            .checked_mul(elem_bytes as usize)
            .ok_or_else(|| "row byte size overflow".to_string())?;
        let expected_bytes = usize::try_from(rows)
            .map_err(|_| "rows overflow".to_string())?
            .checked_mul(row_bytes)
            .ok_or_else(|| "table byte size overflow".to_string())?;
        if host_table_bytes.len() != expected_bytes {
            return Err(format!(
                "host_table_bytes len {} != expected {expected_bytes}",
                host_table_bytes.len()
            ));
        }

        #[derive(Clone)]
        struct HostTileSource {
            bytes: Arc<[u8]>,
            row_bytes: usize,
        }

        impl TileSource for HostTileSource {
            fn bring(
                &self,
                runs: &[TileRun<'_>],
                staging: &mut Tensor,
            ) -> Result<Option<seismic::kernel::PendingDispatch>, String> {
                let text = |e: seismic::TensorError| e.to_string();
                let mut staged_bytes = Vec::new();
                for run in runs {
                    for &tile in run.tiles {
                        let start = (tile as usize) * self.row_bytes;
                        let end = start + self.row_bytes;
                        staged_bytes.extend_from_slice(&self.bytes[start..end]);
                    }
                }
                staging.write_from_host(&staged_bytes).map_err(text)?;
                let mut offset = 0usize;
                for run in runs {
                    let count = run.tiles.len();
                    let byte_len = count * self.row_bytes;
                    run.slots
                        .clone()
                        .write_from_host(&staged_bytes[offset..offset + byte_len])
                        .map_err(text)?;
                    offset += byte_len;
                }
                Ok(None)
            }

        }

        let source = HostTileSource {
            bytes: host_table_bytes,
            row_bytes,
        };
        let table = DeviceTable::new(
            charges,
            element,
            element,
            rows,
            &[width],
            slots,
            slots,
            TableFlights {
                flights: FlightDepth::SERIAL,
                lanes: 1,
                fronts: false,
            },
            DirectoryForm::Dense,
            Box::new(source),
            None,
        )?;
        table.seed(charges)?;
        let table = Arc::new(table);
        let binding = WeightBinding::from_tensors(table.slots_tensor(), None, None, next_id);
        Ok((binding, Self::Streamed(table)))
    }
}

/// All immutable resident model weights bound for Seismic execution with
/// zero tensor copies.
#[derive(Clone, Debug)]
pub struct TargetWeights {
    pub embedding: WeightBinding,
    pub embedding_table: EmbeddingTable,
    pub entry_norm: Option<WeightBinding>,
    pub blocks: Vec<BlockWeightIndex>,
    pub sublayers: HashMap<WeightRole, WeightBinding>,
    pub output_norm: Option<WeightBinding>,
    pub output: OutputWeights,
    /// Zero-copy reshaped views needed by hyper-connection stream kernels
    /// (`HyperConnectionNorm` `[S * H] -> [S, H]`, mixer output `[H, K] -> [1, H, K]`).
    pub stream_views: HashMap<WeightRole, Tensor>,
    pub total_weight_bytes: u64,
}

impl TargetWeights {
    /// Map a [`ResidentTarget`] and [`Decoder`] into zero-copy external
    /// buffer bindings.
    pub fn from_resident(resident: &ResidentTarget, decoder: &Decoder) -> Result<Self, String> {
        if resident.blocks != decoder.blocks.len() {
            return Err(format!(
                "resident target block count ({}) does not match decoder ({})",
                resident.blocks,
                decoder.blocks.len()
            ));
        }

        let mut next_id = WEIGHT_ALLOC_ID_BASE;
        let embedding = WeightBinding::from_resident(&resident.embedding, &mut next_id);
        let embedding_table = EmbeddingTable::from_resident(resident.embedding.table())?;

        let entry_norm = match &decoder.entry.norm {
            Some(EntryNorm::Rms { .. }) => {
                let role = WeightRole {
                    scope: WeightScope::Target,
                    kind: WeightKind::EntryNorm,
                };
                let weight = resident.sublayers.get(role)?;
                Some(WeightBinding::from_resident(weight, &mut next_id))
            }
            _ => None,
        };

        let mut sublayers = HashMap::new();
        let mut block_roles: Vec<Vec<WeightRole>> = vec![Vec::new(); resident.blocks];

        for (&role, weight) in resident.sublayers.iter() {
            let binding = WeightBinding::from_resident(weight, &mut next_id);
            if let WeightScope::TargetSublayer(SublayerIndex { block, .. }) = role.scope {
                let block_idx = block as usize;
                if block_idx < block_roles.len() {
                    block_roles[block_idx].push(role);
                }
            }
            sublayers.insert(role, binding);
        }

        if let Some(bank) = &resident.bank {
            for (role, values, scale) in bank.resident_target_weights()? {
                let binding =
                    WeightBinding::from_tensors(&values, scale.as_ref(), None, &mut next_id);
                if let WeightScope::TargetSublayer(SublayerIndex { block, .. }) = role.scope {
                    let block_idx = block as usize;
                    if block_idx < block_roles.len() {
                        block_roles[block_idx].push(role);
                    }
                }
                sublayers.insert(role, binding);
            }
        }

        for roles in &mut block_roles {
            roles.sort_by_key(|role| format!("{role:?}"));
        }

        let blocks = block_roles
            .into_iter()
            .enumerate()
            .map(|(block, roles)| BlockWeightIndex { block, roles })
            .collect();

        let output_norm = resident
            .output_norm
            .as_ref()
            .map(|w| WeightBinding::from_resident(w, &mut next_id));

        let output = match &resident.output {
            ResidentOutput::Packed(w) => {
                OutputWeights::Packed(WeightBinding::from_resident(w, &mut next_id))
            }
            ResidentOutput::Progressive(planes) => OutputWeights::Progressive {
                top: WeightBinding::from_resident(
                    planes.plane(ProgressivePlane::Top),
                    &mut next_id,
                ),
                next: WeightBinding::from_resident(
                    planes.plane(ProgressivePlane::Next),
                    &mut next_id,
                ),
                rest: WeightBinding::from_resident(
                    planes.plane(ProgressivePlane::Rest),
                    &mut next_id,
                ),
                scales: WeightBinding::from_resident(
                    planes.plane(ProgressivePlane::Scales),
                    &mut next_id,
                ),
                radius: WeightBinding::from_resident(
                    planes.plane(ProgressivePlane::Radius),
                    &mut next_id,
                ),
            },
        };

        let total_weight_bytes = resident.storage_bytes().unwrap_or_else(|_| {
            let mut total = embedding.total_bytes();
            if let Some(norm) = &entry_norm {
                total = total.saturating_add(norm.total_bytes());
            }
            for w in sublayers.values() {
                total = total.saturating_add(w.total_bytes());
            }
            if let Some(norm) = &output_norm {
                total = total.saturating_add(norm.total_bytes());
            }
            total = total.saturating_add(match &output {
                OutputWeights::Packed(w) => w.total_bytes(),
                OutputWeights::Progressive {
                    top,
                    next,
                    rest,
                    scales,
                    radius,
                } => top
                    .total_bytes()
                    .saturating_add(next.total_bytes())
                    .saturating_add(rest.total_bytes())
                    .saturating_add(scales.total_bytes())
                    .saturating_add(radius.total_bytes()),
            });
            total
        });

        let stream_views = Self::build_stream_views(&sublayers, decoder);

        Ok(Self {
            embedding,
            embedding_table,
            entry_norm,
            blocks,
            sublayers,
            output_norm,
            output,
            stream_views,
            total_weight_bytes,
        })
    }

    /// Populate zero-copy reshaped views for hyper-connection stream weights
    /// and `project_rows` (`[1, out_dim, in_dim]`) projections.
    pub(crate) fn build_stream_views(
        sublayers: &HashMap<WeightRole, WeightBinding>,
        decoder: &Decoder,
    ) -> HashMap<WeightRole, Tensor> {
        let mut stream_views = HashMap::new();
        let has_hc = matches!(&decoder.residual, ResidualForm::HyperConnections(_));
        if let ResidualForm::HyperConnections(hc) = &decoder.residual {
            let s = hc.streams;
            let h = decoder.hidden;
            for (&role, binding) in sublayers {
                match role.kind {
                    WeightKind::HyperConnectionNorm
                    | WeightKind::NGramKeyNorm
                    | WeightKind::NGramQueryNorm
                    | WeightKind::NGramGate
                    | WeightKind::NGramConvolutionNorm => match binding.values.extents() {
                        [wide] if *wide == s * h => {
                            if let Ok(reshaped) = binding.values.tensor().reshape(&[s, h]) {
                                stream_views.insert(role, reshaped);
                            }
                        }
                        [s_dim, h_dim] if *s_dim == s && *h_dim == h => {
                            stream_views.insert(role, binding.values.tensor().clone());
                        }
                        _ => {}
                    },
                    WeightKind::NGramConvolution => match binding.values.extents() {
                        [wide, k] if *wide == s * h => {
                            if let Ok(reshaped) = binding.values.tensor().reshape(&[s, h, *k]) {
                                stream_views.insert(role, reshaped);
                            }
                        }
                        [s_dim, h_dim, _k] if *s_dim == s && *h_dim == h => {
                            stream_views.insert(role, binding.values.tensor().clone());
                        }
                        _ => {}
                    },
                    _ => {}
                }
            }
        }
        for (&role, binding) in sublayers {
            if role.kind == WeightKind::StateSpaceNorm {
                if let WeightScope::TargetSublayer(SublayerIndex { block, sublayer }) = role.scope {
                    if let Some(Operator::StateSpace(ss)) = decoder
                        .blocks
                        .get(block as usize)
                        .and_then(|b| b.sublayers.get(sublayer as usize))
                        .map(|s| &s.op)
                    {
                        if ss.head_width > 0 && ss.norm_group.is_multiple_of(ss.head_width) {
                            let u = ss.norm_group / ss.head_width;
                            if u > 0 && ss.heads.is_multiple_of(u) {
                                let g = ss.heads / u;
                                let p = ss.head_width;
                                if let Ok(reshaped) = binding.values.tensor().reshape(&[g, u, p]) {
                                    stream_views.insert(role, reshaped);
                                }
                            }
                        }
                    }
                }
                continue;
            }
            let has_post_norm_tail = matches!(
                role.scope,
                WeightScope::TargetSublayer(SublayerIndex { block, sublayer })
                    if decoder
                        .blocks
                        .get(block as usize)
                        .and_then(|b| b.sublayers.get(sublayer as usize))
                        .is_some_and(|s| matches!(
                            s.output,
                            magnitude_family_contracts::OutputForm::PostNorm(_)
                                | magnitude_family_contracts::OutputForm::ScaledPostNorm { .. }
                                | magnitude_family_contracts::OutputForm::GatedPostNorm { .. }
                        ))
            );
            let need_3d = match role.kind {
                WeightKind::NGramKey | WeightKind::NGramValue => true,
                WeightKind::AttentionOutput | WeightKind::RecurrentOutput => {
                    has_hc || has_post_norm_tail
                }
                WeightKind::DenseDown => has_post_norm_tail,
                _ => false,
            };
            if need_3d {
                if let [out_dim, in_dim] = binding.values.extents() {
                    if let Ok(reshaped) =
                        binding.values.tensor().reshape(&[1, *out_dim, *in_dim])
                    {
                        stream_views.insert(role, reshaped);
                    }
                }
            }
        }
        stream_views
    }

    /// Look up a sublayer weight by `(block, sublayer, kind)`.
    pub fn sublayer_weight(
        &self,
        block: u32,
        sublayer: u32,
        kind: WeightKind,
    ) -> Option<&WeightBinding> {
        let role = WeightRole {
            scope: WeightScope::TargetSublayer(SublayerIndex { block, sublayer }),
            kind,
        };
        self.sublayers.get(&role)
    }

    /// Look up any weight by its full [`WeightRole`].
    pub fn role(&self, role: WeightRole) -> Option<&WeightBinding> {
        self.sublayers.get(&role)
    }
}

/// Zero-copy binding for one attention-history KV plane from [`StateStore`].
#[derive(Clone, Debug)]
pub struct HistoryPlaneBinding {
    pub plane_index: usize,
    pub domain: HistoryDomainId,
    pub component_index: usize,
    pub layer: LayerRef,
    pub vector: VectorKind,
    pub name: PlaneName,
    pub row_bytes: usize,
    pub slab_rows: u32,
    pub base_row: usize,
    pub binding: BufferBinding,
}

impl HistoryPlaneBinding {
    fn from_plane(plane: PlaneBuffer) -> Self {
        let alloc_id = KV_PLANE_ALLOC_ID_BASE + plane.plane_index as u64;
        let binding = BufferBinding::from_tensor(&plane.buffer, alloc_id);
        Self {
            plane_index: plane.plane_index,
            domain: plane.domain,
            component_index: plane.component_index,
            layer: plane.layer,
            vector: plane.vector,
            name: plane.name,
            row_bytes: plane.row_bytes,
            slab_rows: plane.slab_rows,
            base_row: plane.base_row,
            binding,
        }
    }
}

/// Zero-copy binding for one recurrent state arena (`ShortConv` / `GatedDelta` /
/// `StateSpace`) from [`StateStore::recurrent_arenas`].
#[derive(Clone, Debug)]
pub struct RecurrentArenaBinding {
    pub component_index: usize,
    pub spec: ComponentSpec,
    /// Exact byte size of one bank's slice for this component.
    pub bank_component_bytes: u64,
    /// Reserved banks in this arena (including bank 0 zero-seed).
    pub bank_count: usize,
    pub binding: BufferBinding,
}

impl RecurrentArenaBinding {
    /// Byte offset of `bank_index` within this component's arena tensor.
    pub fn bank_byte_offset(&self, bank_index: usize) -> Result<u64, String> {
        if bank_index >= self.bank_count {
            return Err(format!(
                "recurrent bank index {bank_index} out of bounds (bank_count = {})",
                self.bank_count
            ));
        }
        (bank_index as u64)
            .checked_mul(self.bank_component_bytes)
            .ok_or_else(|| "recurrent bank byte offset overflow".into())
    }
}

/// Constant per-attention-block rotary tables materialized once on device.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RotaryBuffers<T = Tensor> {
    /// `[P] u32` coordinate axis indices (`Index<4>`).
    pub components: T,
    /// `[P] f32` inverse frequencies.
    pub frequencies: T,
    /// `[P] f32` rotary amplitudes.
    pub amplitudes: T,
}

impl RotaryBuffers {
    /// Exact device allocation byte sizes made by [`Self::for_decoder`].
    pub fn allocation_sizes(decoder: &Decoder) -> Result<Vec<u64>, String> {
        use crate::operators::attention::rotary_components;
        let mut sizes = Vec::new();
        for block in &decoder.blocks {
            let attn = block.sublayers.iter().find_map(|s| match &s.op {
                Operator::Attention(a) => Some(a.as_ref()),
                _ => None,
            });
            if let Some(attn) = attn {
                let pairs = rotary_components(&attn.rotary)?.len() as u64;
                let bytes = pairs.saturating_mul(4);
                if bytes > 0 {
                    sizes.push(bytes);
                    sizes.push(bytes);
                    sizes.push(bytes);
                }
            }
        }
        Ok(sizes)
    }

    /// Materialize rotary tables for every attention block in `decoder` once on
    /// `charges.device()`. Non-attention blocks hold `None`.
    pub fn for_decoder(
        charges: &Charges,
        decoder: &Decoder,
    ) -> Result<Vec<Option<Self>>, String> {
        use crate::operators::attention::{
            rotary_amplitudes, rotary_components, rotary_frequencies,
        };
        let mut out = Vec::with_capacity(decoder.blocks.len());
        for block in &decoder.blocks {
            let attn = block.sublayers.iter().find_map(|s| match &s.op {
                Operator::Attention(a) => Some(a.as_ref()),
                _ => None,
            });
            if let Some(attn) = attn {
                let comp_i32 = rotary_components(&attn.rotary)?;
                let freq = rotary_frequencies(&attn.rotary);
                let amp = rotary_amplitudes(&attn.rotary);
                let pairs = comp_i32.len();
                let comp_u32: Vec<u32> = comp_i32
                    .iter()
                    .map(|&c| {
                        u32::try_from(c)
                            .map_err(|_| format!("invalid negative rotary component index {c}"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let comp_bytes: Vec<u8> = comp_u32
                    .iter()
                    .flat_map(|&c| c.to_le_bytes())
                    .collect();
                let freq_bytes: Vec<u8> = freq.iter().flat_map(|v| v.to_le_bytes()).collect();
                let amp_bytes: Vec<u8> = amp.iter().flat_map(|v| v.to_le_bytes()).collect();
                    let components =
                        Tensor::from_host(charges, Element::u32(), &[pairs as u64], &comp_bytes)
                            .map_err(|e| format!("rotary_components upload failed: {e}"))?;
                    seismic::kernel::record_host_tensor_shadow(&components, &comp_bytes);
                    seismic::kernel::certify_host_indices_u32(&components, &comp_u32, 4, None)
                        .map_err(|e| format!("certify rotary_components against 4: {e}"))?;
                    let frequencies =
                        Tensor::from_host(charges, Element::f32(), &[pairs as u64], &freq_bytes)
                            .map_err(|e| format!("rotary_frequencies upload failed: {e}"))?;
                    let amplitudes =
                        Tensor::from_host(charges, Element::f32(), &[pairs as u64], &amp_bytes)
                            .map_err(|e| format!("rotary_amplitudes upload failed: {e}"))?;
                out.push(Some(Self {
                    components,
                    frequencies,
                    amplitudes,
                }));
            } else {
                out.push(None);
            }
        }
        Ok(out)
    }
}

/// Constant per-block n-gram hash tables materialized once on device.
#[derive(Clone)]
pub struct NGramBuffers {
    /// Sublayer index of the `Operator::NGramInput` within its block.
    pub sublayer_index: usize,
    /// `[C + 1] u64` hash multipliers.
    pub multipliers: Tensor,
    /// `[C * P] u64` table sizes per head.
    pub sizes: Tensor,
    /// `[C * P] u64` table row offsets per head.
    pub offsets: Tensor,
    /// Optional `[V] u32` token compression map.
    pub map: Option<Tensor>,
    /// Optional boundary token index.
    pub boundary: Option<u64>,
    /// Fill token value for missing/cut predecessors.
    pub fill: u32,
    /// RMS norm epsilon for `ngram_gate`.
    pub epsilon: f32,
    /// Causal convolution dilation when `mixing` is present.
    pub dilation: Option<u32>,
    /// Host row-hashing rule used to queue paged rows on a [`StoredTable`].
    pub hash: NGramHash,
    /// Host-paged [`StoredTable`] when this block's `NGramTable` is `TableFill::Stored`.
    pub stored: Option<Arc<StoredTable>>,
}

impl NGramBuffers {
    /// Exact device allocation byte sizes made by [`Self::for_decoder`].
    pub fn allocation_sizes(decoder: &Decoder) -> Vec<u64> {
        let mut sizes = Vec::new();
        for block in &decoder.blocks {
            let found = block.sublayers.iter().find_map(|s| match &s.op {
                Operator::NGramInput(ng) => Some(ng.as_ref()),
                _ => None,
            });
            if let Some(ng) = found {
                let mult = (ng.hash.multipliers.len() as u64).saturating_mul(8);
                let sz = (ng.hash.sizes.len() as u64).saturating_mul(8);
                let off = (ng.hash.offsets.len() as u64).saturating_mul(8);
                if mult > 0 {
                    sizes.push(mult);
                }
                if sz > 0 {
                    sizes.push(sz);
                }
                if off > 0 {
                    sizes.push(off);
                }
                if let Some(tm) = &ng.hash.token_map {
                    let map_bytes = (tm.len() as u64).saturating_mul(4);
                    if map_bytes > 0 {
                        sizes.push(map_bytes);
                    }
                }
            }
        }
        sizes
    }

    /// Materialize constant n-gram hash tables for every block with an
    /// `Operator::NGramInput` sublayer once on `charges.device()`.
    pub fn for_decoder(
        charges: &Charges,
        decoder: &Decoder,
    ) -> Result<Vec<Option<Self>>, String> {
        let mut out = Vec::with_capacity(decoder.blocks.len());
        for block in &decoder.blocks {
            let found = block
                .sublayers
                .iter()
                .enumerate()
                .find_map(|(idx, s)| match &s.op {
                    Operator::NGramInput(ng) => Some((idx, ng.as_ref())),
                    _ => None,
                });
            if let Some((sublayer_index, ng)) = found {
                let mult_bytes: Vec<u8> = ng
                    .hash
                    .multipliers
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                let size_bytes: Vec<u8> =
                    ng.hash.sizes.iter().flat_map(|v| v.to_le_bytes()).collect();
                let off_bytes: Vec<u8> = ng
                    .hash
                    .offsets
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                let multipliers = Tensor::from_host(
                    charges,
                    Element::u64(),
                    &[ng.hash.multipliers.len() as u64],
                    &mult_bytes,
                )
                .map_err(|e| format!("ngram multipliers upload failed: {e}"))?;
                let sizes = Tensor::from_host(
                    charges,
                    Element::u64(),
                    &[ng.hash.sizes.len() as u64],
                    &size_bytes,
                )
                .map_err(|e| format!("ngram sizes upload failed: {e}"))?;
                let offsets = Tensor::from_host(
                    charges,
                    Element::u64(),
                    &[ng.hash.offsets.len() as u64],
                    &off_bytes,
                )
                .map_err(|e| format!("ngram offsets upload failed: {e}"))?;
                let map = if let Some(tm) = &ng.hash.token_map {
                    let map_bytes: Vec<u8> = tm.iter().flat_map(|v| v.to_le_bytes()).collect();
                    Some(
                        Tensor::from_host(
                            charges,
                            Element::u32(),
                            &[tm.len() as u64],
                            &map_bytes,
                        )
                        .map_err(|e| format!("ngram token_map upload failed: {e}"))?,
                    )
                } else {
                    None
                };
                let fill = u32::try_from(ng.hash.fill)
                    .map_err(|_| "ngram hash fill value exceeds u32".to_string())?;
                let dilation = ng
                    .mixing
                    .as_ref()
                    .map(|m| u32::try_from(m.dilation))
                    .transpose()
                    .map_err(|_| "ngram convolution dilation exceeds u32".to_string())?;
                out.push(Some(Self {
                    sublayer_index,
                    multipliers,
                    sizes,
                    offsets,
                    map,
                    boundary: ng.hash.boundary,
                    fill,
                    epsilon: ng.epsilon as f32,
                    dilation,
                    hash: ng.hash.clone(),
                    stored: None,
                }));
            } else {
                out.push(None);
            }
        }
        Ok(out)
    }

    /// Attach [`StoredTable`] handles and their `[R, F] i32` slot directories
    /// from `resident` to any block whose `NGramTable` was loaded as
    /// `TableFill::Stored`.
    pub(crate) fn attach_stored_tables(
        tables: &mut [Option<Self>],
        resident: &ResidentTarget,
    ) -> Result<(), String> {
        for (block_idx, stored) in resident.sublayers.stored_blocks()? {
            let slot = tables
                .get_mut(block_idx)
                .and_then(|entry| entry.as_mut())
                .ok_or_else(|| {
                    format!(
                        "resident stored table for block {block_idx} has no matching NGramInput"
                    )
                })?;
            slot.stored = Some(stored);
        }
        Ok(())
    }
}

/// Zero-copy reshaped QSA pooled indexer history plane views for one block's
/// `Attention` layer (`LayerRef::IndexKeys { block, part: 0 }`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct IndexerPlaneViews<T = Tensor> {
    pub window_domain: usize,
    pub block_domain: usize,
    pub window_slab_rows: u32,
    pub block_slab_rows: u32,
    /// `[TW, C, W] f32` zero-copy reshape of the Window key plane (`C = 1` for
    /// Mean, `C = 2` for SoftmaxGated).
    pub window_keys_3d: T,
    /// `[TW, 4] i32` Window coordinates plane.
    pub window_coords: T,
    /// `[TB, W] f32` Block pooled keys plane.
    pub block_keys: T,
}


/// The two mutually exclusive indexer contracts admitted by attention.
/// Token selections pool their own keys. Secondary selections index the
/// pooled rows of a specific owner and may reuse another block's picks.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SelectionPlanes<T = Tensor> {
    Units(IndexerPlaneViews<T>),
    Picked(PickedPlanes<T>),
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PendingPlanes<T> {
    pub domain: usize,
    pub slab_rows: u32,
    pub projections: T,
    pub coords: T,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PickedPlanes<T> {
    pub owner: u32,
    pub part: u32,
    pub picker: u32,
    pub picker_part: u64,
    pub candidate_producer: Option<u32>,
    pub block_domain: usize,
    pub block_slab_rows: u32,
    /// Attention and the pool producer see the same backing with different ranks.
    pub rows: T,
    pub block_rows: T,
    pub keys: T,
    pub window: Option<PendingPlanes<T>>,
}

impl<T> SelectionPlanes<T> {
    pub(super) fn project<U>(&self, view: impl Fn(&T) -> U) -> SelectionPlanes<U> {
        match self {
            Self::Units(v) => SelectionPlanes::Units(IndexerPlaneViews {
                window_domain: v.window_domain,
                block_domain: v.block_domain,
                window_slab_rows: v.window_slab_rows,
                block_slab_rows: v.block_slab_rows,
                window_keys_3d: view(&v.window_keys_3d),
                window_coords: view(&v.window_coords),
                block_keys: view(&v.block_keys),
            }),
            Self::Picked(p) => SelectionPlanes::Picked(PickedPlanes {
                owner: p.owner,
                part: p.part,
                picker: p.picker,
                picker_part: p.picker_part,
                candidate_producer: p.candidate_producer,
                block_domain: p.block_domain,
                block_slab_rows: p.block_slab_rows,
                rows: view(&p.rows),
                block_rows: view(&p.block_rows),
                keys: view(&p.keys),
                window: p.window.as_ref().map(|w| PendingPlanes {
                    domain: w.domain,
                    slab_rows: w.slab_rows,
                    projections: view(&w.projections),
                    coords: view(&w.coords),
                }),
            }),
        }
    }

    pub(super) fn units(&self) -> Option<&IndexerPlaneViews<T>> {
        match self {
            Self::Units(v) => Some(v),
            Self::Picked(_) => None,
        }
    }

    pub(super) fn picked(&self) -> Option<&PickedPlanes<T>> {
        match self {
            Self::Picked(v) => Some(v),
            Self::Units(_) => None,
        }
    }
}

/// Zero-copy reshaped recurrent arena views for one block's `NGramInput`.
#[derive(Clone,Debug,PartialEq,Eq,PartialOrd,Ord,Hash)]
pub struct NGramArenaViews<T=Tensor> {
    /// `[N, C + T] u32` token window view (reshaped from `[N, C + T, 1]`).
    pub token_window: T,
    /// Optional `[N, R, S, H] f32` convolution window view (reshaped from `[N, R, S * H]`).
    pub conv_window: Option<T>,
}

/// Recurrent arena component indices for one block's `NGramInput` sublayer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockNGramSlots {
    pub conv_window: Option<usize>,
    pub token_window: usize,
}

/// Recurrent arena component indices for one decoder block (matching
/// `ModelStateLayout::derive` component ordering).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockRecurrentSlots {
    None,
    BlockAttention {
        key: usize,
        value: usize,
        attention_post: usize,
        ffn_post: usize,
    },
    ShortConv {
        window: usize,
    },
    GatedDelta {
        window: usize,
        delta: usize,
        tape: usize,
    },
    StateSpace {
        window: usize,
        state: usize,
        tape: usize,
    },
}

/// Walk in the same sublayer order as magnitude_state::layout::block_state.
/// Repeated visits share weights, never their recurrent component numbers.
fn recurrent_slots(
    decoder: &Decoder,
) -> impl Iterator<Item = (BlockRecurrentSlots, Option<BlockNGramSlots>)> + '_ {
    use magnitude_family_contracts::{HistoryRows, RowProducer};
    let mut components = 0usize..;
    let mut allocate = move || components.next().expect("recurrent component index");
    decoder.blocks.iter().map(move |block| {
        let mut mixer = BlockRecurrentSlots::None;
        let mut ngram = None;
        let (mut key, mut value, mut attention_post, mut ffn_post) = (None, None, None, None);
        for sublayer in &block.sublayers {
            match &sublayer.op {
                Operator::Attention(attention) => {
                    if let HistoryRows::Own(RowProducer::Projected(rows)) = &attention.fresh().rows {
                        key = rows.key_conv.as_ref().map(|_| allocate());
                        value = rows.value_conv.as_ref().map(|_| allocate());
                    }
                }
                Operator::ShortConv(_) => {
                    mixer = BlockRecurrentSlots::ShortConv { window: allocate() };
                }
                Operator::GatedDelta(_) => {
                    mixer = BlockRecurrentSlots::GatedDelta {
                        window: allocate(),
                        delta: allocate(),
                        tape: allocate(),
                    };
                }
                Operator::StateSpace(_) => {
                    mixer = BlockRecurrentSlots::StateSpace {
                        window: allocate(),
                        state: allocate(),
                        tape: allocate(),
                    };
                }
                Operator::NGramInput(ng) => {
                    ngram = Some(BlockNGramSlots {
                        conv_window: ng.mixing.as_ref().map(|_| allocate()),
                        token_window: allocate(),
                    });
                }
                _ => {}
            }
            if sublayer.post_conv.is_some() {
                let window = allocate();
                match &sublayer.op {
                    Operator::Attention(_) => attention_post = Some(window),
                    Operator::DenseFfn(_) | Operator::RoutedFfn(_) => ffn_post = Some(window),
                    _ => {}
                }
            }
        }
        if let (Some(key), Some(value), Some(attention_post), Some(ffn_post)) =
            (key, value, attention_post, ffn_post)
        {
            mixer = BlockRecurrentSlots::BlockAttention { key, value, attention_post, ffn_post };
        }
        (mixer, ngram)
    })
}

pub fn block_recurrent_slots(decoder: &Decoder) -> Vec<BlockRecurrentSlots> {
    recurrent_slots(decoder).map(|(slots, _)| slots).collect()
}

pub fn block_ngram_slots(decoder: &Decoder) -> Vec<Option<BlockNGramSlots>> {
    recurrent_slots(decoder).map(|(_, slots)| slots).collect()
}

/// Resolved KV history plane binding for one `(layer, vector)`: either a
/// single dense plane (`Codec::Dense`) or a paired `(codes, coeffs)` multi-plane
/// representation (`Codec::Affine` for `AffineK8` / `AffineV4`).
#[derive(Clone, Copy, Debug)]
pub enum KvHistoryBinding<'a> {
    Dense(&'a HistoryPlaneBinding),
    Affine {
        codes: &'a HistoryPlaneBinding,
        coeffs: &'a HistoryPlaneBinding,
    },
}

impl<'a> KvHistoryBinding<'a> {
    pub fn domain(&self) -> HistoryDomainId {
        match self {
            Self::Dense(p) => p.domain,
            Self::Affine { codes, .. } => codes.domain,
        }
    }

    pub fn slab_rows(&self) -> u32 {
        match self {
            Self::Dense(p) => p.slab_rows,
            Self::Affine { codes, .. } => codes.slab_rows,
        }
    }
}

/// Live zero-copy state bindings for one target step, spanning KV attention
/// history slabs and recurrent (`ShortConv` / `GatedDelta` / `StateSpace`)
/// state arenas.
#[derive(Clone, Debug)]
pub struct StateBindings {
    pub kv_planes: Vec<HistoryPlaneBinding>,
    pub recurrent_arenas: Vec<RecurrentArenaBinding>,
    pub recurrent_slab_banks: u32,
    pub kv_cache_bytes: u64,
    pub recurrent_state_bytes: u64,
}

impl StateBindings {
    /// Logical slot numbers are shared by shape projection and live binding.
    pub fn recurrent_arena(&self, index: usize) -> Option<&RecurrentArenaBinding> {
        self.recurrent_arenas.get(index).filter(|arena| arena.component_index == index)
    }

    /// Fork all physical state as one set. The logical slot, shape and
    /// representation metadata stay identical even when two views overlap.
    pub fn isolated(&self, charges: &Charges) -> Result<Self, String> {
        let mut copy = self.clone();
        let mut bindings: Vec<&mut BufferBinding> = copy.kv_planes.iter_mut()
            .map(|p| &mut p.binding)
            .chain(copy.recurrent_arenas.iter_mut().map(|a| &mut a.binding))
            .collect();
        let views: Vec<_> = bindings.iter().map(|b| b.tensor()).collect();
        let copies = Tensor::isolated_views(charges, &views).map_err(|e| e.to_string())?;
        assert_eq!(bindings.len(), copies.len());
        for (binding, tensor) in bindings.drain(..).zip(copies) {
            binding.tensor = tensor;
        }
        Ok(copy)
    }


    /// Bind the live [`StateStore`] slabs and recurrent arenas with zero copies.
    pub fn bind_store(plan: &StateResourcePlan, store: &StateStore) -> Result<Self, String> {
        let planes = store
            .history_planes()
            .map_err(|e| format!("failed to bind history planes: {e}"))?;
        let arenas = store.recurrent_arenas();
        let specs = store.component_specs();
        let bank_count = store
            .recurrent_bank_count()
            .map_err(|e| format!("failed to read recurrent bank count: {e}"))?;
        let recurrent_slab_banks = store.bank_slab_banks().max(1) as u32;
        Self::from_store_parts(plan, planes, &arenas, specs, bank_count, recurrent_slab_banks)
    }

    pub(crate) fn from_store_parts(
        plan: &StateResourcePlan,
        planes: Vec<PlaneBuffer>,
        arenas: &[Tensor],
        specs: &[ComponentSpec],
        bank_count: usize,
        recurrent_slab_banks: u32,
    ) -> Result<Self, String> {
        let mut kv_planes = Vec::with_capacity(planes.len());
        let mut kv_cache_bytes = 0u64;
        for plane in planes {
            let bound = HistoryPlaneBinding::from_plane(plane);
            kv_cache_bytes = kv_cache_bytes.saturating_add(bound.binding.byte_len());
            kv_planes.push(bound);
        }

        if arenas.len() != specs.len() && !arenas.is_empty() {
            return Err(format!(
                "recurrent arena count ({}) does not match component spec count ({})",
                arenas.len(),
                specs.len()
            ));
        }
        let mut recurrent_arenas = Vec::with_capacity(arenas.len());
        let mut recurrent_state_bytes = 0u64;
        for (component_index, (arena, spec)) in arenas.iter().zip(specs.iter()).enumerate() {
            let bank_component_bytes = spec.bytes()? as u64;
            let alloc_id = RECURRENT_ARENA_ALLOC_ID_BASE + component_index as u64;
            let binding = BufferBinding::from_tensor(arena, alloc_id);
            recurrent_state_bytes = recurrent_state_bytes.saturating_add(binding.byte_len());
            recurrent_arenas.push(RecurrentArenaBinding {
                component_index,
                spec: spec.clone(),
                bank_component_bytes,
                bank_count,
                binding,
            });
        }

        // Fall back to plan startup bytes if backing slabs are lazily unallocated.
        if kv_cache_bytes == 0 && recurrent_state_bytes == 0 {
            let (planned_kv, planned_rec) = Self::planned_footprint(plan);
            kv_cache_bytes = planned_kv;
            recurrent_state_bytes = planned_rec;
        }

        Ok(Self {
            kv_planes,
            recurrent_arenas,
            recurrent_slab_banks,
            kv_cache_bytes,
            recurrent_state_bytes,
        })
    }

    /// Analytical `(kv_bytes, recurrent_bytes)` footprint derived from
    /// [`StateResourcePlan`] before a live store step is bound.
    pub fn planned_footprint(plan: &StateResourcePlan) -> (u64, u64) {
        let target = plan.target_state();
        let kv_bytes: u64 = target
            .domains
            .iter()
            .map(|d| (d.rows as u64).saturating_mul(d.row_bytes))
            .fold(0u64, u64::saturating_add);
        let recurrent_bytes = target.recurrent_pool_bytes;
        (kv_bytes, recurrent_bytes)
    }

    /// Total live KV + recurrent state bytes for `StepMemoryFootprint`.
    pub fn total_state_bytes(&self) -> u64 {
        self.kv_cache_bytes.saturating_add(self.recurrent_state_bytes)
    }

    /// Iterate all KV history planes belonging to `layer`.
    pub fn kv_planes_for_layer(
        &self,
        layer: LayerRef,
    ) -> impl Iterator<Item = &HistoryPlaneBinding> {
        self.kv_planes.iter().filter(move |p| p.layer == layer)
    }

    /// Look up an unambiguous KV history plane by `(layer, vector, name)`.
    pub fn kv_plane(
        &self,
        layer: LayerRef,
        vector: VectorKind,
        name: PlaneName,
    ) -> Option<&HistoryPlaneBinding> {
        let mut matching = self.kv_planes.iter()
            .filter(|p| p.layer == layer && p.vector == vector && p.name == name);
        let plane = matching.next()?;
        matching.next().is_none().then_some(plane)
    }

    /// Look up both `(codes, coefficients)` planes for a `Codec::Affine` KV
    /// history vector (`AffineK8` / `AffineV4`).
    pub fn kv_affine_planes(
        &self,
        layer: LayerRef,
        vector: VectorKind,
    ) -> Option<(&HistoryPlaneBinding, &HistoryPlaneBinding)> {
        let codes = self.kv_plane(layer, vector, PlaneName::Codes)?;
        let coeffs = self.kv_plane(layer, vector, PlaneName::Coefficients)?;
        Some((codes, coeffs))
    }

    /// Resolve the KV history binding for `(layer, vector, codec)`: single
    /// dense plane for `Codec::Dense`, or paired `(codes, coeffs)` planes for
    /// `Codec::Affine`.
    pub fn kv_history(
        &self,
        layer: LayerRef,
        vector: VectorKind,
        codec: Codec,
    ) -> Option<KvHistoryBinding<'_>> {
        match codec {
            Codec::Dense { .. } => self
                .kv_plane(layer, vector, PlaneName::Dense)
                .map(KvHistoryBinding::Dense),
            Codec::Affine { .. } => {
                let (codes, coeffs) = self.kv_affine_planes(layer, vector)?;
                Some(KvHistoryBinding::Affine { codes, coeffs })
            }
            Codec::RotatedLloydMax { .. } => None,
        }
    }

    /// Build zero-copy reshaped n-gram recurrent arena views (`[N, C + T]`
    /// token window and optional `[N, R, S, H]` convolution window) for every
    /// block in `decoder`.
    pub fn ngram_arena_views(
        &self,
        decoder: &Decoder,
    ) -> Result<Vec<Option<NGramArenaViews>>, String> {
        let slots = block_ngram_slots(decoder);
        let streams = match &decoder.residual {
            ResidualForm::HyperConnections(hc) => hc.streams,
            _ => 1,
        };
        let hidden = decoder.hidden;
        let mut out = Vec::with_capacity(slots.len());
        for (block_idx, slot) in slots.into_iter().enumerate() {
            let Some(slot) = slot else {
                out.push(None);
                continue;
            };
            let tok_arena = self.recurrent_arena(slot.token_window).ok_or_else(|| {
                format!(
                    "missing NGram token window arena {} for block {block_idx}",
                    slot.token_window
                )
            })?;
            let tok_ext = tok_arena.binding.extents();
            let token_window = if tok_ext.len() == 3 && tok_ext[2] == 1 {
                tok_arena
                    .binding
                    .tensor()
                    .reshape(&[tok_ext[0], tok_ext[1]])
                    .map_err(|e| format!("reshape NGram token window for block {block_idx}: {e}"))?
            } else {
                tok_arena.binding.tensor().clone()
            };
            let conv_window = if let Some(conv_idx) = slot.conv_window {
                let conv_arena = self.recurrent_arena(conv_idx).ok_or_else(|| {
                    format!(
                        "missing NGram conv window arena {conv_idx} for block {block_idx}"
                    )
                })?;
                let c_ext = conv_arena.binding.extents();
                let view = if c_ext.len() == 3 && c_ext[2] == streams * hidden {
                    conv_arena
                        .binding
                        .tensor()
                        .reshape(&[c_ext[0], c_ext[1], streams, hidden])
                        .map_err(|e| {
                            format!("reshape NGram conv window for block {block_idx}: {e}")
                        })?
                } else {
                    conv_arena.binding.tensor().clone()
                };
                Some(view)
            } else {
                None
            };
            out.push(Some(NGramArenaViews {
                token_window,
                conv_window,
            }));
        }
        Ok(out)
    }

    /// Build the admitted selection views once per physical backing. A pooled
    /// source's pending projections and completed rows have identical logical
    /// plane names. Only the block domain carrying its index keys selects rows.
    pub fn indexer_plane_views(
        &self,
        decoder: &Decoder,
    ) -> Result<Vec<Option<SelectionPlanes>>, String> {
        self.selection_views(decoder, &KvPlaneIndex::from_planes(&self.kv_planes))
    }

    pub(super) fn selection_views(
        &self,
        decoder: &Decoder,
        index: &KvPlaneIndex,
    ) -> Result<Vec<Option<SelectionPlanes>>, String> {
        use crate::operators::attention::{picked_source, selected_read, PickedSource};
        use magnitude_family_contracts::Candidates;

        let dense = |layer, vector, domain: Option<HistoryDomainId>| {
            index.select(&self.kv_planes, layer, vector, PlaneName::Dense, |d| {
                domain.is_none_or(|expected| expected == d)
            }).ok_or_else(|| format!("missing {layer:?} {vector:?} plane in {domain:?}"))
        };
        let pending = |layer, width: u64, pool: &Pool| -> Result<PendingPlanes<Tensor>, String> {
            let coords = dense(layer, VectorKind::Value, None)?;
            let keys = dense(layer, VectorKind::Key, Some(coords.domain))?;
            let channels = if matches!(pool, Pool::SoftmaxGated { .. }) { 2 } else { 1 };
            let tw = *keys.binding.extents().first()
                .ok_or_else(|| format!("empty {layer:?} window geometry"))?;
            let projections = keys.binding.tensor().reshape(&[tw, channels, width])
                .map_err(|e| format!("reshape {layer:?} pending rows: {e}"))?;
            Ok(PendingPlanes {
                domain: keys.domain.0,
                slab_rows: keys.slab_rows,
                projections,
                coords: coords.binding.tensor().clone(),
            })
        };
        let mut out: Vec<Option<SelectionPlanes>> = Vec::with_capacity(decoder.blocks.len());
        for (idx, block) in decoder.blocks.iter().enumerate() {
            let Some(attn) = block.sublayers.iter().find_map(|s| match &s.op {
                Operator::Attention(a) => Some(a),
                _ => None,
            }) else {
                out.push(None);
                continue;
            };
            let current = idx as u32;
            let Some(source) = picked_source(attn).map_err(|e| e.to_string())? else {
                let Some(read) = selected_read(&attn.fresh().reads).map_err(|e| e.to_string())? else {
                    out.push(None);
                    continue;
                };
                let layer = LayerRef::IndexKeys { block: current, part: 0 };
                let window = pending(layer, read.indexer.width, &read.keys.pool)?;
                let keys = index.select(
                    &self.kv_planes, layer, VectorKind::Key, PlaneName::Dense,
                    |domain| domain.0 != window.domain,
                ).ok_or_else(|| format!("missing block keys for {layer:?}"))?;
                out.push(Some(SelectionPlanes::Units(IndexerPlaneViews {
                    window_domain: window.domain,
                    block_domain: keys.domain.0,
                    window_slab_rows: window.slab_rows,
                    block_slab_rows: keys.slab_rows,
                    window_keys_3d: window.projections,
                    window_coords: window.coords,
                    block_keys: keys.binding.tensor().clone(),
                })));
                continue;
            };
            let prior = |block: u32| out.get(block as usize)
                .and_then(Option::as_ref)
                .and_then(SelectionPlanes::picked)
                .ok_or_else(|| format!("missing picked source block {block} for block {idx}"));
            let views = match source {
                PickedSource::Own { part, rows, .. } => {
                    let layer = LayerRef::Pooled { block: current, part };
                    let keys = dense(LayerRef::IndexKeys { block: current, part }, VectorKind::Key, None)?;
                    let plane = dense(layer, VectorKind::Key, Some(keys.domain))?;
                    let tb = *keys.binding.extents().first()
                        .ok_or_else(|| format!("empty {layer:?} block geometry"))?;
                    let as_rows = |shape: &[u64]| plane.binding.tensor().reshape(shape)
                        .map_err(|e| format!("reshape {layer:?} pooled rows: {e}"));
                    PickedPlanes {
                        owner: current,
                        part,
                        picker: current,
                        picker_part: u64::from(part),
                        candidate_producer: None,
                        block_domain: keys.domain.0,
                        block_slab_rows: keys.slab_rows,
                        rows: as_rows(&[tb, 1, attn.width])?,
                        block_rows: as_rows(&[tb, attn.width])?,
                        keys: keys.binding.tensor().clone(),
                        window: (rows.rate > 1).then(|| pending(layer, attn.width, &rows.pool)).transpose()?,
                    }
                }
                PickedSource::Reindex { source, part, indexer } => {
                    let original = prior(source.block)?;
                    assert_eq!((original.owner, original.part), (source.block, part));
                    PickedPlanes {
                        picker: current,
                        picker_part: u64::from(part),
                        candidate_producer: match indexer.candidates {
                            Candidates::Restrict { source, .. } => Some(source.block),
                            _ => None,
                        },
                        window: None,
                        ..original.clone()
                    }
                }
                PickedSource::Reused { source, part, picker, picker_part } => {
                    let selected = prior(picker.block)?;
                    assert_eq!((selected.owner, selected.part), (source.block, part));
                    assert_eq!((selected.picker, selected.picker_part), (picker.block, picker_part));
                    PickedPlanes { window: None, candidate_producer: None, ..selected.clone() }
                }
            };
            out.push(Some(SelectionPlanes::Picked(views)));
        }
        Ok(out)
    }

}

#[derive(Clone, Debug, PartialEq, Eq)]
struct KvPlaneIdentity {
    tensor: TensorIdentity,
    // A reused allocation can serve a different key in KvPlaneIndex.
    plane: (LayerRef, VectorKind, PlaneName),
    component_index: usize,
    base_row: usize,
    row_bytes: usize,
    slab_rows: u32,
    domain: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RecurrentArenaIdentity {
    tensor: TensorIdentity,
    component_index: usize,
    spec: ComponentSpec,
    bank_count: usize,
}

/// Structural backing identity of a [`StateBindings`] or [`StateStore`].
///
/// Captures every slab tensor identity, slab row count, domain index, and
/// recurrent bank layout that a cached [`super::bind::BoundStepTemplate`]
/// pins. Any slab growth, release, or reallocation changes this identity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StateBackingIdentity {
    kv_planes: Vec<KvPlaneIdentity>,
    recurrent_arenas: Vec<RecurrentArenaIdentity>,
    recurrent_slab_banks: u32,
}

impl StateBackingIdentity {
    pub(crate) fn from_bindings(state: &StateBindings) -> Self {
        let kv_planes = state
            .kv_planes
            .iter()
            .map(|p| KvPlaneIdentity {
                tensor: TensorIdentity::of(p.binding.tensor()),
                plane: (p.layer, p.vector, p.name),
                component_index: p.component_index,
                base_row: p.base_row,
                row_bytes: p.row_bytes,
                slab_rows: p.slab_rows,
                domain: p.domain.0,
            })
            .collect();
        let recurrent_arenas = state
            .recurrent_arenas
            .iter()
            .map(|a| RecurrentArenaIdentity {
                tensor: TensorIdentity::of(a.binding.tensor()),
                component_index: a.component_index,
                spec: a.spec.clone(),
                bank_count: a.bank_count,
            })
            .collect();
        Self {
            kv_planes,
            recurrent_arenas,
            recurrent_slab_banks: state.recurrent_slab_banks,
        }
    }

    /// Zero-allocation check whether `state` has the exact same backing slabs,
    /// arenas, and slab parameters.
    #[inline]
    pub(crate) fn matches_bindings(&self, state: &StateBindings) -> bool {
        if self.recurrent_slab_banks != state.recurrent_slab_banks
            || self.kv_planes.len() != state.kv_planes.len()
            || self.recurrent_arenas.len() != state.recurrent_arenas.len()
        {
            return false;
        }
        for (expected, actual) in self.kv_planes.iter().zip(state.kv_planes.iter()) {
            if expected.plane != (actual.layer, actual.vector, actual.name)
                || expected.component_index != actual.component_index
                || expected.base_row != actual.base_row
                || expected.row_bytes != actual.row_bytes
                || expected.slab_rows != actual.slab_rows
                || expected.domain != actual.domain.0
                || !expected.tensor.matches(actual.binding.tensor())
            {
                return false;
            }
        }
        for (expected, actual) in self
            .recurrent_arenas
            .iter()
            .zip(state.recurrent_arenas.iter())
        {
            if expected.component_index != actual.component_index
                || expected.spec != actual.spec
                || expected.bank_count != actual.bank_count
                || !expected.tensor.matches(actual.binding.tensor())
            {
                return false;
            }
        }
        true
    }

    /// Zero-allocation check against live [`StateStore`] parts before
    /// constructing any [`HistoryPlaneBinding`] or reshaped views.
    #[inline]
    pub(crate) fn matches_store_parts(
        &self,
        planes: &[PlaneBuffer],
        arenas: &[Tensor],
        specs: &[ComponentSpec],
        bank_count: usize,
        recurrent_slab_banks: u32,
    ) -> bool {
        macro_rules! changed {
            ($field:literal, $condition:expr) => {
                if $condition {
                    seismic::host_trace::event("state", "miss", || $field.to_owned());
                    return false;
                }
            };
        }
        changed!("recurrent slab banks", self.recurrent_slab_banks != recurrent_slab_banks);
        changed!("KV plane count", self.kv_planes.len() != planes.len());
        changed!("recurrent arena count", self.recurrent_arenas.len() != arenas.len());
        changed!("component count", !arenas.is_empty() && specs.len() != arenas.len());
        for (expected, actual) in self.kv_planes.iter().zip(planes.iter()) {
            changed!("KV plane identity", expected.plane != (actual.layer, actual.vector, actual.name));
            changed!("KV component", expected.component_index != actual.component_index);
            changed!("KV base row", expected.base_row != actual.base_row);
            changed!("KV row bytes", expected.row_bytes != actual.row_bytes);
            changed!("KV slab rows", expected.slab_rows != actual.slab_rows);
            changed!("KV domain", expected.domain != actual.domain.0);
            changed!("KV tensor backing", !expected.tensor.matches(&actual.buffer));
        }
        for (i, (expected, actual)) in self.recurrent_arenas.iter().zip(arenas).enumerate() {
            changed!("recurrent component", expected.component_index != i);
            changed!("recurrent component specification", expected.spec != specs[i]);
            changed!("recurrent bank count", expected.bank_count != bank_count);
            changed!("recurrent tensor backing", !expected.tensor.matches(actual));
        }
        true
    }
}

/// O(1) lookup index over [`StateBindings::kv_planes`] keyed by
/// `(LayerRef, VectorKind, PlaneName)`.
#[derive(Clone, Debug, Default)]
pub(crate) struct KvPlaneIndex {
    // A pooled vector has two representations, its pending window and
    // completed blocks. Neither may win merely by being enumerated first.
    by_key: HashMap<(LayerRef, VectorKind, PlaneName), (usize, Option<usize>)>,
}

impl KvPlaneIndex {
    pub(crate) fn from_planes(kv_planes: &[HistoryPlaneBinding]) -> Self {
        let mut by_key = HashMap::with_capacity(kv_planes.len());
        for (idx, plane) in kv_planes.iter().enumerate() {
            let (first, second) = by_key
                .entry((plane.layer, plane.vector, plane.name))
                .or_insert((idx, None));
            if *first != idx {
                assert!(second.replace(idx).is_none(), "more than two domains for one plane");
                assert_ne!(kv_planes[*first].domain, plane.domain, "duplicate plane in one domain");
            }
        }
        Self { by_key }
    }

    #[inline]
    pub(crate) fn kv_plane<'a>(
        &self,
        kv_planes: &'a [HistoryPlaneBinding],
        layer: LayerRef,
        vector: VectorKind,
        name: PlaneName,
    ) -> Option<&'a HistoryPlaneBinding> {
        self.select(kv_planes, layer, vector, name, |_| true)
    }

    fn select<'a>(
        &self,
        kv_planes: &'a [HistoryPlaneBinding],
        layer: LayerRef,
        vector: VectorKind,
        name: PlaneName,
        accepts: impl Fn(HistoryDomainId) -> bool,
    ) -> Option<&'a HistoryPlaneBinding> {
        let &(first, second) = self.by_key.get(&(layer, vector, name))?;
        let first = &kv_planes[first];
        let second = second.map(|i| &kv_planes[i]).filter(|p| accepts(p.domain));
        match (accepts(first.domain), second) {
            (true, None) => Some(first),
            (false, matched) => matched,
            (true, Some(_)) => None,
        }
    }

    #[inline]
    pub(crate) fn kv_history<'a>(
        &self,
        kv_planes: &'a [HistoryPlaneBinding],
        layer: LayerRef,
        vector: VectorKind,
        codec: Codec,
    ) -> Option<KvHistoryBinding<'a>> {
        match codec {
            Codec::Dense { .. } => self
                .kv_plane(kv_planes, layer, vector, PlaneName::Dense)
                .map(KvHistoryBinding::Dense),
            Codec::Affine { .. } => {
                let codes = self.kv_plane(kv_planes, layer, vector, PlaneName::Codes)?;
                let coeffs = self.kv_plane(kv_planes, layer, vector, PlaneName::Coefficients)?;
                Some(KvHistoryBinding::Affine { codes, coeffs })
            }
            Codec::RotatedLloydMax { .. } => None,
        }
    }
}

/// Cached [`StateBindings`] + pre-resolved O(1) KV plane index and reshaped
/// NGram / QSA indexer views, pinned by [`StateBackingIdentity`] so
/// steady-state decode steps do zero `.reshape()` calls or plane scans.
pub(crate) struct CachedState {
    pub(super) shapes: std::sync::OnceLock<Result<std::sync::Arc<super::bind::workload::StateShapes>, String>>,
    pub generation: u64,
    pub identity: StateBackingIdentity,
    pub bindings: StateBindings,
    pub kv_index: KvPlaneIndex,
    pub ngram_arenas: Vec<Option<NGramArenaViews>>,
    pub indexer_planes: Vec<Option<SelectionPlanes>>,
}

impl CachedState {
    /// Reuse `*cached` if `store`'s backing slabs and arenas are unchanged;
    /// otherwise bind and pre-resolve views once and bump `*next_generation`.
    pub(crate) fn refresh_from_store<'a>(
        cached: &'a mut Option<Self>,
        next_generation: &mut u64,
        plan: &StateResourcePlan,
        store: &StateStore,
        decoder: &Decoder,
    ) -> Result<&'a Self, String> {
        let planes = store
            .history_planes()
            .map_err(|e| format!("failed to bind history planes: {e}"))?;
        let arenas = store.recurrent_arenas();
        let bank_count = store
            .recurrent_bank_count()
            .map_err(|e| format!("failed to read recurrent bank count: {e}"))?;
        let recurrent_slab_banks = store.bank_slab_banks().max(1) as u32;

        let is_hit = cached.as_ref().is_some_and(|c| {
            c.identity
                .matches_store_parts(&planes, &arenas, store.component_specs(), bank_count, recurrent_slab_banks)
        });
        if is_hit {
            seismic::host_trace::event("state", "hit", || format!("generation {}", cached.as_ref().unwrap().generation));
            return Ok(cached.as_ref().expect("cached state verified above"));
        }

        let bindings = StateBindings::from_store_parts(
            plan,
            planes,
            &arenas,
            store.component_specs(),
            bank_count,
            recurrent_slab_banks,
        )?;
        let identity = StateBackingIdentity::from_bindings(&bindings);
        let kv_index = KvPlaneIndex::from_planes(&bindings.kv_planes);
        let ngram_arenas = bindings.ngram_arena_views(decoder)?;
        let indexer_planes = bindings.selection_views(decoder, &kv_index)?;

        *next_generation = next_generation.saturating_add(1);
        seismic::host_trace::event("state", "register", || format!("generation {next_generation} ({})",
            if cached.is_none() { "cold binding" } else { "replace mismatched binding" }));
        *cached = Some(Self {
            shapes: Default::default(),
            generation: *next_generation,
            identity,
            bindings,
            kv_index,
            ngram_arenas,
            indexer_planes,
        });
        Ok(cached.as_ref().expect("cached state just populated"))
    }
}
