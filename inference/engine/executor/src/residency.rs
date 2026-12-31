//! Authoritative device residency for family-neutral semantic weights.
//!
//! Artifact parsing supplies immutable stored slices. This module validates
//! their logical descriptor, imports them through the once-prepared execution
//! path, and owns the sole cache of resulting device tensors.

use crate::device_table::{
    DeviceTable, KeptRows, ResidentTable, StoredRows, TileRun, TileSource,
};
use crate::planning::ImportPlan;
use crate::programs::ProgramSubmission;
use crate::programs::native_import::NativeImportProgram;
use crate::stored_table::StoredTable;
use crate::{
    AllocationError, ExecutionPlan, ImportLaunchInputs, ImportProgram, InvariantError,
    ResidentWeightSlot, ResourceAllocator, ResourceDomainId, SubmitError, ValidatedImportLaunch,
    WeightPlan, WeightStorageIdentity,
};
use magnitude_artifacts::{
    Error as ArtifactError, FileSource,
    gguf::{Encoding, GgufArtifact},
};
use magnitude_family_contracts::{WeightDescriptor, WeightRole};
use seismic::{
    DType, Device, Element, GgufScales, Grid, NativeTensorBatch, Tensor, TraceDetail,
    TracedSubmission, memory::TransientBuffer,
};
use std::{
    cell::RefCell,
    collections::{BTreeMap, HashMap, HashSet},
    fmt,
    rc::Rc,
    sync::Arc,
    time::{Duration, Instant},
};

#[derive(Debug)]
pub enum WeightImportError {
    Artifact(ArtifactError),
    /// A weight's file could not be opened for reads past the cache.
    Read(seismic_io::Error),
    Invalid(String),
    Device(String),
    /// An allocation in `contract` storage its store or driver refused: it
    /// needed `required` bytes where `available` were left, for `reason`.
    Refused { contract: seismic::Contract, required: u64, available: u64, reason: String },
    Allocation(AllocationError),
    Attestation(crate::CatalogError),
    Submit(SubmitError),
    Completion(crate::DeviceError),
    Invariant(InvariantError),
}

impl fmt::Display for WeightImportError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Artifact(error) => write!(formatter, "weight source: {error}"),
            Self::Read(error) => write!(formatter, "weight source: {error}"),
            Self::Invalid(message) => formatter.write_str(message),
            Self::Device(message) => write!(formatter, "weight device import: {message}"),
            Self::Refused { contract, required, available, reason } => {
                if reason.is_empty() {
                    write!(formatter, "{contract:?} storage requires {required} bytes; {available} bytes available")
                } else {
                    write!(formatter, "{contract:?} storage requires {required} bytes; {available} bytes available ({reason})")
                }
            }
            Self::Allocation(error) => error.fmt(formatter),
            Self::Attestation(error) => error.fmt(formatter),
            Self::Submit(error) => error.fmt(formatter),
            Self::Completion(error) => error.fmt(formatter),
            Self::Invariant(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for WeightImportError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Artifact(error) => Some(error),
            Self::Read(error) => Some(error),
            Self::Allocation(error) => Some(error),
            Self::Attestation(error) => Some(error),
            Self::Submit(error) => Some(error),
            Self::Completion(error) => Some(error),
            Self::Invariant(error) => Some(error),
            Self::Invalid(_) | Self::Device(_) | Self::Refused { .. } => None,
        }
    }
}

impl From<WeightImportError> for seismic::BuildError {
    /// An allocation the device refused for capacity is a refusal; anything
    /// else a failure.
    fn from(error: WeightImportError) -> Self {
        match error {
            WeightImportError::Refused {
                required,
                available,
                ..
            } => Self::Refused {
                required,
                available,
            },
            WeightImportError::Allocation(error) => error.into(),
            other => Self::Failed(other.to_string()),
        }
    }
}

impl From<seismic_io::Error> for WeightImportError {
    fn from(error: seismic_io::Error) -> Self {
        Self::Read(error)
    }
}

impl From<ArtifactError> for WeightImportError {
    fn from(error: ArtifactError) -> Self {
        Self::Artifact(error)
    }
}

impl From<String> for WeightImportError {
    fn from(message: String) -> Self {
        Self::Invalid(message)
    }
}

impl From<&str> for WeightImportError {
    fn from(message: &str) -> Self {
        Self::Invalid(message.to_owned())
    }
}

impl WeightImportError {
    /// A tensor allocation in `contract` storage that failed: refused for
    /// room where the device's ledger refused it (its capacity refusal),
    /// else the device's failure.
    pub(crate) fn allocating(contract: seismic::Contract, error: &seismic::TensorError) -> Self {
        match error {
            seismic::TensorError::Execution(execution) => match execution.capacity_refusal() {
                Some((required, available)) => Self::Refused {
                    contract,
                    required,
                    available,
                    reason: execution.to_string(),
                },
                None => Self::Device(error.to_string()),
            },
            error => Self::Device(error.to_string()),
        }
    }

    /// [`Self::allocating`] of a resource allocation in `contract` storage.
    pub(crate) fn of_allocation(contract: seismic::Contract, error: AllocationError) -> Self {
        match error {
            AllocationError::Tensor(error) => Self::allocating(contract, &error),
            error => Self::Allocation(error),
        }
    }
}

fn invalid(message: impl Into<String>) -> WeightImportError {
    WeightImportError::Invalid(message.into())
}

/// A validated dense byte range retained from an immutable artifact source.
#[derive(Clone, Debug)]
pub struct StoredTensor {
    pub source: Arc<FileSource>,
    pub offset: u64,
    pub nbytes: u64,
    pub dtype: DType,
    pub shape: Vec<u64>,
}

impl StoredTensor {
    pub fn read(&self) -> Result<TransientBuffer, WeightImportError> {
        let length = usize::try_from(self.nbytes)
            .map_err(|_| invalid("tensor exceeds the host address range"))?;
        let mut data = TransientBuffer::zeroed(length)
            .map_err(|error| invalid(format!("stored tensor buffer of {length} bytes: {error}")))?;
        self.source.read_into(self.offset, &mut data)?;
        Ok(data)
    }
}

/// The byte range of a stored grid of block scales
/// (`ImportTransform::ScaleBlocks`), one scale of `grid` a tile.
#[derive(Clone, Debug)]
pub struct StoredGrid {
    pub source: Arc<FileSource>,
    pub offset: u64,
    pub nbytes: u64,
    pub grid: Grid,
}

impl StoredGrid {
    pub fn read(&self) -> Result<TransientBuffer, WeightImportError> {
        let length = usize::try_from(self.nbytes)
            .map_err(|_| invalid("scale grid exceeds the host address range"))?;
        let mut data = TransientBuffer::zeroed(length)
            .map_err(|error| invalid(format!("scale grid buffer of {length} bytes: {error}")))?;
        self.source.read_into(self.offset, &mut data)?;
        Ok(data)
    }

    fn slice_experts(&self, start: u64, count: u64, experts: u64) -> Option<Self> {
        if experts == 0 || count == 0 || !self.nbytes.is_multiple_of(experts) {
            return None;
        }
        let per = self.nbytes / experts;
        let offset = self.offset.checked_add(start.checked_mul(per)?)?;
        let nbytes = count.checked_mul(per)?;
        Some(Self { source: self.source.clone(), offset, nbytes, grid: self.grid })
    }
}

/// The byte ranges of one stored part a weight appends
/// (`ImportTransform::AppendRows`): its own, and its grid's where it is
/// under one.
#[derive(Clone, Debug)]
pub struct StoredPart {
    pub source: Arc<FileSource>,
    pub offset: u64,
    pub nbytes: u64,
    pub grid: Option<StoredGrid>,
}

impl StoredPart {
    pub(crate) fn read(&self) -> Result<crate::import_transforms::PartBytes, WeightImportError> {
        let length = usize::try_from(self.nbytes)
            .map_err(|_| invalid("stored part exceeds the host address range"))?;
        let mut bytes = TransientBuffer::zeroed(length)
            .map_err(|error| invalid(format!("stored part buffer of {length} bytes: {error}")))?;
        self.source.read_into(self.offset, &mut bytes)?;
        Ok(crate::import_transforms::PartBytes {
            bytes,
            grid: self.grid.as_ref().map(StoredGrid::read).transpose()?,
        })
    }

    fn slice_experts(&self, start: u64, count: u64, experts: u64) -> Option<Self> {
        if experts == 0 || count == 0 || !self.nbytes.is_multiple_of(experts) {
            return None;
        }
        let per = self.nbytes / experts;
        let offset = self.offset.checked_add(start.checked_mul(per)?)?;
        let nbytes = count.checked_mul(per)?;
        let grid = match &self.grid {
            Some(g) => Some(g.slice_experts(start, count, experts)?),
            None => None,
        };
        Some(Self { source: self.source.clone(), offset, nbytes, grid })
    }
}

/// Storage representation of one semantic model weight: its stored tensor,
/// and the parts whose rows it appends, which the host's transforms read
/// (`import_transforms::upload_bytes`).
#[derive(Clone, Debug)]
pub enum Stored {
    Dense {
        tensor: StoredTensor,
        parts: Vec<StoredPart>,
        /// Companion dense tensor read alongside `tensor` by a host import
        /// transform (`ImportTransform::MultiplyBySigmoid`).
        companion: Option<StoredTensor>,
    },
    /// Blocks of `encoding`, scaled by their own scales or, with a `grid`,
    /// by its block scales (`seismic::GgufScales`).
    GgmlBlocks {
        source: Arc<FileSource>,
        offset: u64,
        nbytes: u64,
        shape: Vec<u64>,
        encoding: Encoding,
        grid: Option<StoredGrid>,
        parts: Vec<StoredPart>,
    },
}

/// The immutable source tensor and the component identity from which it was
/// resolved. Only artifact lookup constructs this import input.
#[derive(Clone, Debug)]
pub struct ImportArtifactTensor {
    artifact: magnitude_artifacts::ArtifactIdentity,
    stored: Stored,
}

impl ImportArtifactTensor {
    pub fn from_gguf(
        artifact: &GgufArtifact,
        descriptor: &WeightDescriptor,
    ) -> Result<Self, WeightImportError> {
        Ok(Self {
            artifact: artifact.identity(),
            stored: Stored::from_gguf(artifact, descriptor)?,
        })
    }

    pub fn artifact(&self) -> magnitude_artifacts::ArtifactIdentity {
        self.artifact
    }
    pub fn stored(&self) -> &Stored {
        &self.stored
    }
}

impl Stored {
    /// A stored tensor read as it is.
    pub fn dense(tensor: StoredTensor) -> Self {
        Self::Dense {
            tensor,
            parts: Vec::new(),
            companion: None,
        }
    }

    /// Companion dense tensor read alongside this weight (`MultiplyBySigmoid`).
    pub fn companion(&self) -> Option<&StoredTensor> {
        match self {
            Self::Dense { companion, .. } => companion.as_ref(),
            Self::GgmlBlocks { .. } => None,
        }
    }

    /// The parts whose rows the weight appends, in order.
    pub fn parts(&self) -> &[StoredPart] {
        match self {
            Self::Dense { parts, .. } | Self::GgmlBlocks { parts, .. } => parts,
        }
    }

    /// The stored tensor's own range (not its parts').
    pub(crate) fn file_range(&self) -> (&Arc<FileSource>, u64, u64) {
        match self {
            Self::Dense { tensor, .. } => (&tensor.source, tensor.offset, tensor.nbytes),
            Self::GgmlBlocks {
                source,
                offset,
                nbytes,
                ..
            } => (source, *offset, *nbytes),
        }
    }

    pub fn shape(&self) -> &[u64] {
        match self {
            Self::Dense { tensor, .. } => &tensor.shape,
            Self::GgmlBlocks { shape, .. } => shape,
        }
    }

    /// The bytes of the source: the stored tensor's, and under a grid its
    /// grid's too, which the source lays planar beside its codes.
    pub fn source_bytes(&self) -> u64 {
        match self {
            Self::Dense { tensor, .. } => tensor.nbytes,
            Self::GgmlBlocks { nbytes, grid, .. } => nbytes + grid.as_ref().map_or(0, |grid| grid.nbytes),
        }
    }

    /// The grid of block scales the stored blocks are read under.
    pub fn grid(&self) -> Option<&StoredGrid> {
        match self {
            Self::Dense { .. } => None,
            Self::GgmlBlocks { grid, .. } => grid.as_ref(),
        }
    }

    pub fn source_element(&self) -> Option<Element> {
        match self {
            Self::Dense { tensor, .. } => Some(Element::dense(tensor.dtype)),
            Self::GgmlBlocks {
                encoding,
                shape,
                grid,
                ..
            } => crate::planning::scaled_source_element(
                *encoding,
                grid.as_ref().map_or(GgufScales::Own, |grid| GgufScales::Grid(grid.grid)),
                shape.last().copied().unwrap_or(1),
            ),
        }
    }

    /// Slice a 3D+ expert stack along its leading expert dimension `[start .. start + count)`,
    /// preserving any companion `StoredGrid` and appended `StoredPart`s so bounded range imports
    /// read only the requested experts instead of the entire stack.
    pub(crate) fn slice_experts(&self, start: u64, count: u64) -> Option<Self> {
        let shape = self.shape();
        if shape.len() < 3 || count == 0 {
            return None;
        }
        let experts = shape[0];
        let end = start.checked_add(count)?;
        if experts == 0 || end > experts {
            return None;
        }
        let mut new_shape = shape.to_vec();
        new_shape[0] = count;
        match self {
            Self::Dense { tensor, parts, companion } => {
                if companion.is_some() || !tensor.nbytes.is_multiple_of(experts) {
                    return None;
                }
                let per = tensor.nbytes / experts;
                let offset = tensor.offset.checked_add(start.checked_mul(per)?)?;
                let nbytes = count.checked_mul(per)?;
                let sliced_parts = parts
                    .iter()
                    .map(|p| p.slice_experts(start, count, experts))
                    .collect::<Option<Vec<_>>>()?;
                Some(Self::Dense {
                    tensor: StoredTensor { offset, nbytes, shape: new_shape, ..tensor.clone() },
                    parts: sliced_parts,
                    companion: None,
                })
            }
            Self::GgmlBlocks { source, offset, nbytes, encoding, grid, parts, .. } => {
                if !nbytes.is_multiple_of(experts) {
                    return None;
                }
                let per = *nbytes / experts;
                let new_offset = offset.checked_add(start.checked_mul(per)?)?;
                let new_nbytes = count.checked_mul(per)?;
                let sliced_grid = match grid {
                    Some(g) => Some(g.slice_experts(start, count, experts)?),
                    None => None,
                };
                let sliced_parts = parts
                    .iter()
                    .map(|p| p.slice_experts(start, count, experts))
                    .collect::<Option<Vec<_>>>()?;
                Some(Self::GgmlBlocks {
                    source: source.clone(),
                    offset: new_offset,
                    nbytes: new_nbytes,
                    shape: new_shape,
                    encoding: *encoding,
                    grid: sliced_grid,
                    parts: sliced_parts,
                })
            }
        }
    }

    /// The first `rows` of the tensor's leading dimension (an expert stack's
    /// first `rows` experts), which lie first in the file: its bytes, and
    /// its scale grid's, in proportion. Refused, saying why, where it appends
    /// stored parts, whose rows no prefix of its own bytes holds, or where its
    /// bytes do not divide evenly into its leading rows.
    fn leading(&self, rows: u64) -> Result<Self, String> {
        let (Self::Dense { parts, .. } | Self::GgmlBlocks { parts, .. }) = self;
        if !parts.is_empty() {
            return Err("it appends stored parts, whose rows no prefix of its own bytes holds".into());
        }
        let stored = *self.shape().first().ok_or("it has no leading dimension")?;
        let divides = || format!("its bytes hold no first {rows} of its {stored} leading rows in proportion");
        let part = |nbytes: u64| crate::planning::leading_bytes(nbytes, stored, rows).ok_or_else(divides);
        match self {
            Self::Dense { tensor, .. } => Ok(Self::Dense {
                tensor: StoredTensor {
                    nbytes: part(tensor.nbytes)?,
                    shape: [&[rows][..], &tensor.shape[1..]].concat(),
                    ..tensor.clone()
                },
                parts: Vec::new(),
                companion: None,
            }),
            Self::GgmlBlocks { source, offset, nbytes, shape, encoding, grid, .. } => Ok(Self::GgmlBlocks {
                source: source.clone(),
                offset: *offset,
                nbytes: part(*nbytes)?,
                shape: [&[rows][..], &shape[1..]].concat(),
                encoding: *encoding,
                grid: match grid {
                    Some(grid) => Some(StoredGrid { nbytes: part(grid.nbytes)?, ..grid.clone() }),
                    None => None,
                },
                parts: Vec::new(),
            }),
        }
    }

    /// The stored tensor `weight` imports: the artifact's tensor `weight`
    /// names ([`Self::from_gguf`]), of which, where `leading`, a plan of an
    /// expert stack's first experts (`WeightPlan::leading`), only those first
    /// rows. A weight whose transforms act per leading record (such as
    /// splitting a fused gate+up stack along its inner row axis) is verified
    /// through `import_transforms::admit_transforms` (which validates both
    /// source-specific transform admission and `descriptor.transformed_shape`).
    pub fn of_plan(
        artifact: &GgufArtifact,
        weight: &crate::WeightPlan,
        leading: bool,
    ) -> Result<Self, WeightImportError> {
        let stored = Self::from_gguf(artifact, &weight.descriptor)?;
        if !leading {
            return Ok(stored);
        }
        stored.leading_for_plan(weight)
    }

    fn leading_for_plan(self, weight: &crate::WeightPlan) -> Result<Self, WeightImportError> {
        let (Some(&rows), Some(&stored_rows)) = (weight.shape.first(), self.shape().first()) else {
            return Err(invalid(format!("{:?} has no leading dimension", weight.descriptor.name)));
        };
        let name = &weight.descriptor.name;
        let leading = self
            .leading(rows)
            .map_err(|reason| invalid(format!("{rows} leading rows of {name:?} ({stored_rows} stored): {reason}")))?;
        let transformed = crate::import_transforms::admit_transforms(
            &weight.descriptor,
            leading.shape(),
            weight.source,
        )
        .map_err(|reason| invalid(format!("leading shape {:?} of {name:?}: {reason}", leading.shape())))?;
        match transformed == weight.shape {
            true => Ok(leading),
            false => Err(invalid(format!(
                "the planned shape {:?} of {name:?} differs from its transformed stored {:?}",
                weight.shape,
                transformed
            ))),
        }
    }

    /// The stored tensor `descriptor` names, with its grid of block scales
    /// where it names one (bound and admitted with the weight,
    /// `Tensors::companion_scale`), and the parts it appends, each with its
    /// own.
    pub fn from_gguf(
        artifact: &GgufArtifact,
        descriptor: &WeightDescriptor,
    ) -> Result<Self, WeightImportError> {
        let grid_of = |name: &str, grid: Grid| {
            let stored = artifact.tensor(name)?;
            Ok::<_, WeightImportError>(StoredGrid {
                source: stored.source,
                offset: stored.offset,
                nbytes: stored.nbytes,
                grid,
            })
        };
        let weight_grid = crate::import_transforms::grid(descriptor);
        let grid = weight_grid.map(|(name, grid)| grid_of(name, grid)).transpose()?;
        let parts = crate::import_transforms::appended(descriptor)
            .iter()
            .map(|part| {
                let tensor = artifact.tensor(&part.tensor)?;
                Ok(StoredPart {
                    source: tensor.source,
                    offset: tensor.offset,
                    nbytes: tensor.nbytes,
                    grid: match (&part.grid, weight_grid) {
                        (Some(name), Some((_, grid))) => Some(grid_of(name, grid)?),
                        (None, None) => None,
                        _ => unreachable!("an admitted part is under a grid exactly when its weight is"),
                    },
                })
            })
            .collect::<Result<Vec<_>, WeightImportError>>()?;
        let tensor = artifact.tensor(&descriptor.name)?;
        let companion = crate::import_transforms::companion_sigmoid(descriptor)
            .map(|name| {
                let companion = artifact.tensor(name)?;
                let dtype = match companion.encoding {
                    Encoding::F32 => DType::F32,
                    Encoding::F16 => DType::F16,
                    Encoding::BF16 => DType::BF16,
                    encoding => {
                        return Err(invalid(format!(
                            "companion tensor {name:?} of {:?} has non-dense encoding {encoding:?}",
                            descriptor.name
                        )));
                    }
                };
                Ok::<_, WeightImportError>(StoredTensor {
                    source: companion.source,
                    offset: companion.offset,
                    nbytes: companion.nbytes,
                    dtype,
                    shape: companion.shape,
                })
            })
            .transpose()?;
        match tensor.encoding {
            Encoding::F32 | Encoding::F16 | Encoding::BF16 => {
                assert!(grid.is_none(), "an admitted dense weight {:?} has no scale grid", descriptor.name);
                Ok(Self::Dense {
                    tensor: StoredTensor {
                        source: tensor.source,
                        offset: tensor.offset,
                        nbytes: tensor.nbytes,
                        dtype: match tensor.encoding {
                            Encoding::F32 => DType::F32,
                            Encoding::F16 => DType::F16,
                            Encoding::BF16 => DType::BF16,
                            _ => unreachable!("dense encoding was matched above"),
                        },
                        shape: tensor.shape,
                    },
                    parts,
                    companion,
                })
            }
            encoding => Ok(Self::GgmlBlocks {
                source: tensor.source,
                offset: tensor.offset,
                nbytes: tensor.nbytes,
                shape: tensor.shape,
                encoding,
                grid,
                parts,
            }),
        }
    }
}

#[derive(Clone)]
pub struct ResidentWeight {
    descriptor: WeightDescriptor,
    tensor: Tensor,
    /// The resident second-level scale (`WeightPlan::scale`): one F32 value
    /// per matrix, bound to its entries' accumulator-scale ports.
    scale: Option<Tensor>,
    /// The resident packing bound (`WeightPlan::bound`), which the import
    /// makes, bound to the packed projection entries' `<weight>_bound` ports.
    bound: Option<Tensor>,
    /// The weight as a gathered table. Of a streamed one `tensor` is the
    /// slots, and every reader of the weight shares the device table.
    table: ResidentTable,
}

impl ResidentWeight {
    /// The weight as its row-gathering readers find it.
    pub fn table(&self) -> &ResidentTable {
        &self.table
    }

    pub fn belongs_to(&self, device: &Device) -> bool {
        self.tensor.belongs_to(device)
    }

    pub fn descriptor(&self) -> &WeightDescriptor {
        &self.descriptor
    }

    pub fn element(&self) -> Element {
        self.tensor.element()
    }

    pub fn tensor(&self) -> &Tensor {
        &self.tensor
    }

    pub fn scale(&self) -> Option<&Tensor> {
        self.scale.as_ref()
    }

    pub fn bound(&self) -> Option<&Tensor> {
        self.bound.as_ref()
    }

    /// The weight of a streamed table: the slots that hold some of its
    /// rows, and the device table they are.
    fn streamed(descriptor: WeightDescriptor, table: Rc<DeviceTable>) -> Self {
        Self {
            descriptor,
            tensor: table.slots_tensor().clone(),
            scale: None,
            bound: None,
            table: ResidentTable::streamed(table),
        }
    }

    /// The weight of a stored table: the slots that hold some of its rows as
    /// stored, and the stored table they are.
    fn stored(descriptor: WeightDescriptor, table: Arc<StoredTable>) -> Self {
        Self {
            descriptor,
            tensor: table.slots_tensor().clone(),
            scale: None,
            bound: None,
            table: ResidentTable::Stored(table),
        }
    }

    /// Every allocation of the weight: its representation (with the record
    /// table its storage holds, `ModelLoadPlan::weight_storage_bytes`), its
    /// scale, its packing bound and a streamed table's directory and
    /// staging.
    pub(crate) fn storage_bytes(&self) -> u64 {
        self.storage_bytes_staging(self.table.staging_bytes())
    }

    /// [`Self::storage_bytes`], its table's stagings counted as `stagings`
    /// bytes: every other allocation as charged now, a stored table's slots
    /// at the records the bank resized them to (`StoredTable::charged_bytes`;
    /// its tensor, the slots' logical view, is its slab store's address
    /// table).
    fn storage_bytes_staging(&self, stagings: u64) -> u64 {
        self.tensor.charged_bytes()
            + self.table.stored().map_or(0, |table| table.charged_bytes())
            + self.scale.as_ref().map_or(0, Tensor::storage_bytes)
            + self.bound.as_ref().map_or(0, Tensor::storage_bytes)
            + self.table.held_bytes()
            + stagings
    }
}

/// Brings a streamed table's tiles from its artifact: read as stored and
/// converted by the entry that would import the whole weight, queued ahead
/// of the step that names them. The device converts them before it runs
/// that step's graphs, and the host does not wait: the conversion's
/// completion guards its staging's reuse.
struct TileImport {
    table: crate::host_tables::HostTable,
    import: crate::native::AttestedImport,
    /// What its conversions' calls are formed through as steps run: charges
    /// that allocate nothing, as an import needs no storage of its own. Its
    /// entries (`import_dense`, `repack_weight`) declare no scratch and
    /// write into the supplied tile slots, whose record table the table's
    /// slots hold from its creation (`DeviceTable::new`).
    unallocating: seismic::Charges,
}

impl TileSource for TileImport {
    fn bring(&self, runs: &[TileRun<'_>], staging: &mut Tensor) -> Result<Option<seismic::NativeTensorBatchCompletion>, String> {
        let failed = |error: &dyn fmt::Display| format!("streamed table rows: {error}");
        let tiles = runs
            .iter()
            .flat_map(|run| run.tiles.iter().copied())
            .collect::<Vec<_>>();
        let tile = staging.extents()[0] / tiles.len() as u64;
        let tile_bytes = tile as usize * self.table.row_bytes();
        let total_bytes = tiles.len() * tile_bytes;
        let gather_all = |out: &mut [u8]| -> Result<(), String> {
            // Tiles that follow one another in the table are read together.
            let mut at = 0;
            while at < tiles.len() {
                let run = (at..tiles.len())
                    .take_while(|next| tiles[*next] == tiles[at] + (*next - at) as u64 * tile)
                    .count();
                self.table
                    .gather_run(
                        tiles[at],
                        &mut out[at * tile_bytes..(at + run) * tile_bytes],
                    )
                    .map_err(|error| failed(&error))?;
                at += run;
            }
            Ok(())
        };
        if let Some(base) = staging
            .shared_address()
            .filter(|_| staging.byte_len() == total_bytes as u64)
        {
            // SAFETY: `staging` is owned exclusively here until submitted below.
            let dst = unsafe { std::slice::from_raw_parts_mut(base.as_ptr(), total_bytes) };
            gather_all(dst)?;
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        } else {
            let mut bytes = TransientBuffer::zeroed(total_bytes)
                .map_err(|error| failed(&error))?;
            gather_all(&mut bytes)?;
            staging
                .write_from_host(&bytes)
                .map_err(|error| failed(&error))?;
        }
        // Every run's conversion is queued in one batch.
        let mut batch = NativeTensorBatch::new(&self.unallocating);
        let mut staged = 0;
        for run in runs {
            let rows = run.tiles.len() as u64 * tile;
            let source = staging
                .slice_leading(staged, staged + rows)
                .map_err(|error| failed(&error))?;
            // A streamed table has no packing bound.
            crate::programs::native_import::enqueue_into(
                &self.import,
                &mut batch,
                &source,
                &run.slots,
                None,
            )
            .map_err(|error| failed(&error))?;
            staged += rows;
        }
        batch.submit().map(Some).map_err(|error| failed(&error))
    }

    fn rows(&self) -> Arc<dyn StoredRows> {
        Arc::new(self.table.clone())
    }
}

impl StoredRows for crate::host_tables::HostTable {
    fn read(&self, first: u64, out: &mut [u8]) -> Result<(), String> {
        self.gather_run(first, out)
            .map_err(|error| format!("streamed table rows: {error}"))
    }
}

/// Cache key for [`ResidencyStore`]. Covers every physical storage parameter
/// checked by [`crate::planning::BankTable::shares_storage_with`] (backing
/// artifact, full descriptor including shape/transforms, source/upload/resident
/// elements, planned shape, scale, packing bound, holding, axis slice, and
/// banked state) so distinct planned layouts never collide in the residency
/// cache.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ResidencyKey {
    artifact: magnitude_artifacts::ArtifactIdentity,
    descriptor: WeightDescriptor,
    source: Element,
    upload: Element,
    resident: Element,
    shape: Vec<u64>,
    scale: Option<crate::planning::WeightScalePlan>,
    bound: u64,
    holding: crate::Holding,
    slice: crate::mesh::AxisSlice,
    banked: bool,
}

impl ResidencyKey {
    fn for_plan(plan: &WeightPlan, banked: bool) -> Self {
        Self {
            artifact: plan.component.identity,
            descriptor: plan.descriptor.clone(),
            source: plan.source,
            upload: plan.upload,
            resident: plan.resident,
            shape: plan.shape.clone(),
            scale: plan.scale.clone(),
            bound: plan.bound,
            holding: plan.holding,
            slice: plan.slice.clone(),
            banked,
        }
    }
}

enum ImportPreparation {
    Resident(ResidentWeight),
    Pending {
        key: ResidencyKey,
        descriptor: WeightDescriptor,
        scale: Option<Tensor>,
        launch: ValidatedImportLaunch,
        program: NativeImportProgram,
    },
}

struct OrderedImport {
    plan: WeightPlan,
    source: Arc<FileSource>,
    offset: u64,
    target: DType,
}

impl OrderedImport {
    fn of(
        artifact: &GgufArtifact,
        weights: &[WeightPlan],
        activation: DType,
    ) -> Result<Vec<Self>, WeightImportError> {
        let mut seen = HashSet::<WeightStorageIdentity>::new();
        let mut ordered = Vec::new();
        // A host-placed weight takes no import entry (`import_progressive`).
        // Nor is a streamed table imported: its rows reach the device as
        // steps name them (`stream_table`); nor a banked expert stack, whose
        // values are its bank's (`open_expert_bank`).
        for plan in weights
            .iter()
            .filter(|plan| !plan.placed_on_host() && plan.holding == crate::Holding::Whole)
        {
            if !seen.insert(plan.storage_identity()) {
                continue;
            }
            let tensor = ImportArtifactTensor::from_gguf(artifact, &plan.descriptor)?;
            let (source, offset, _) = tensor.stored().file_range();
            ordered.push(OrderedImport {
                plan: plan.clone(),
                source: source.clone(),
                offset,
                target: plan.resident.dtype().unwrap_or(activation),
            });
        }
        // A split component's tensors live in several files: order each
        // file's tensors contiguously, read in file order.
        ordered.sort_by(|left, right| {
            left.source
                .path()
                .cmp(right.source.path())
                .then(left.offset.cmp(&right.offset))
        });
        Ok(ordered)
    }

    /// What every import of one batch shares: its file.
    fn file(&self) -> *const FileSource {
        Arc::as_ptr(&self.source)
    }
}

/// Coarse host costs of the most recent batched component import. The caller
/// can use these alongside its total import duration to identify work outside
/// preparation (the sources' reads among it), submission, waiting, and
/// publication.
#[derive(Clone, Copy, Debug, Default)]
pub struct ImportReport {
    pub batches: usize,
    pub weights: usize,
    pub preparing: Duration,
    pub submitting: Duration,
    pub waiting: Duration,
    pub publishing: Duration,
}

/// Observes a component import in resident bytes: completed, then total.
pub type ImportObserver = Box<dyn FnMut(u64, u64)>;

/// The resident bytes of the component import in progress and where they are
/// reported.
struct ImportProgress {
    completed: u64,
    total: u64,
    observer: ImportObserver,
}

/// The component whose import brought a weight into a residency cache: the
/// target's, at load, or an optional component's, by its loader
/// ([`ComponentLoader`]). A weight a later component finds in the cache
/// stays the importer's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Importer {
    Target,
    Head,
    Vision,
}

/// A completed import in a residency cache: the weight, its importer, and
/// a streamed table's stagings as imported, at the floor's class; those it
/// holds beyond it for a group's class are the group's. Everything else the
/// weight holds is read as charged now (`ResidentWeight::storage_bytes`):
/// a stored table's slots are resized by the bank after import.
struct Imported {
    weight: ResidentWeight,
    importer: Importer,
    stagings: u64,
}

/// A residency cache's completed imports, each with its importer, so every
/// importer's bytes are its own imports' and never what is left of another's.
/// One cache, shared: the store imports into it, and a component it imported
/// reads its own bytes from it after the store is gone
/// ([`crate::ResidentTarget`]).
#[derive(Clone, Default)]
pub(crate) struct Imports(Rc<RefCell<HashMap<ResidencyKey, Imported>>>);

impl Imports {
    fn get(&self, key: &ResidencyKey) -> Option<ResidentWeight> {
        self.0.borrow().get(key).map(|imported| imported.weight.clone())
    }

    /// Cache `weight`, `importer`'s import: its bytes as imported.
    fn insert(&self, key: ResidencyKey, weight: ResidentWeight, importer: Importer) -> u64 {
        let bytes = weight.storage_bytes();
        let stagings = weight.table.staging_bytes();
        self.0.borrow_mut().insert(key, Imported { weight, importer, stagings });
        bytes
    }

    /// The bytes of `importer`'s imports ([`Imported`]). Tied roles share
    /// one key and one allocation; a failed component import may leave a
    /// partial set, which this still counts exactly.
    pub(crate) fn bytes(&self, importer: Importer) -> Result<u64, &'static str> {
        self.0
            .borrow()
            .values()
            .filter(|imported| imported.importer == importer)
            .try_fold(0u64, |bytes, imported| {
                bytes
                    .checked_add(imported.weight.storage_bytes_staging(imported.stagings))
                    .ok_or("resident cache charge overflows")
            })
    }

    /// Drop `importer`'s imports; every other importer's stay resident with
    /// their storage identity.
    fn release(&self, importer: Importer) {
        self.0.borrow_mut().retain(|_, imported| imported.importer != importer);
    }

    /// Snapshot all `ResidentTable::Whole` weights owned by `importer` into
    /// host byte buffers without mutating the cache. Returns `Ok(None)` if any
    /// weight owned by `importer` is streamed/stored (not parkable) or if
    /// `importer` owns no weights.
    fn snapshot_whole_to_host(
        &self,
        importer: Importer,
    ) -> Result<Option<(Vec<(ResidencyKey, ParkedWeight)>, u64)>, crate::ResidencyError> {
        let map = self.0.borrow();
        let mut weights = Vec::new();
        let mut total_bytes: u64 = 0;
        for (key, imported) in map.iter() {
            if imported.importer != importer {
                continue;
            }
            if !matches!(imported.weight.table, ResidentTable::Whole) {
                return Ok(None);
            }
            let tensor = ParkedTensor::from_device(&imported.weight.tensor)?;
            let scale = imported
                .weight
                .scale
                .as_ref()
                .map(ParkedTensor::from_device)
                .transpose()?;
            let bound = imported
                .weight
                .bound
                .as_ref()
                .map(ParkedTensor::from_device)
                .transpose()?;
            let bytes = imported.weight.storage_bytes_staging(imported.stagings);
            total_bytes = total_bytes
                .checked_add(bytes)
                .ok_or_else(|| crate::ResidencyError::Invalid("parked component byte count overflows".into()))?;
            weights.push((
                key.clone(),
                ParkedWeight {
                    descriptor: imported.weight.descriptor.clone(),
                    tensor,
                    scale,
                    bound,
                },
            ));
        }
        if weights.is_empty() {
            return Ok(None);
        }
        Ok(Some((weights, total_bytes)))
    }

    fn len(&self) -> usize {
        self.0.borrow().len()
    }

}

/// One device tensor snapshotted to host RAM for reversible component parking.
pub(crate) struct ParkedTensor {
    element: Element,
    extents: Vec<u64>,
    bytes: Vec<u8>,
}

impl ParkedTensor {
    fn from_device(tensor: &Tensor) -> Result<Self, crate::ResidencyError> {
        let bytes = tensor.read_to_host().map_err(|error| {
            crate::ResidencyError::Import(WeightImportError::Device(format!(
                "park component D2H read failed: {error}"
            )))
        })?;
        Ok(Self {
            element: tensor.element(),
            extents: tensor.extents().to_vec(),
            bytes,
        })
    }

    fn restore_to_device(&self, charges: &seismic::Charges) -> Result<Tensor, crate::ResidencyError> {
        Tensor::from_host(charges, self.element, &self.extents, &self.bytes).map_err(|error| {
            crate::ResidencyError::Import(WeightImportError::allocating(
                seismic::Contract::DeviceOnly,
                &error,
            ))
        })
    }
}

/// One `ResidentTable::Whole` weight snapshotted to host RAM.
pub(crate) struct ParkedWeight {
    descriptor: WeightDescriptor,
    tensor: ParkedTensor,
    scale: Option<ParkedTensor>,
    bound: Option<ParkedTensor>,
}

/// A component's own `ResidentTable::Whole` weights parked in host RAM so
/// device VRAM can be temporarily reclaimed (e.g. for wide target prefill)
/// and restored via direct H2D without disk I/O or CPU repack.
pub(crate) struct ParkedComponent {
    weights: Vec<(ResidencyKey, ParkedWeight)>,
    total_bytes: u64,
    _host_claim: Option<crate::memory::ledger::Claim>,
}

impl ParkedComponent {
    pub(crate) fn total_bytes(&self) -> u64 {
        self.total_bytes
    }
}

/// Sole cache and importer for one planned device. Resident components are
/// assembled from this store before their numerical programs are bound.
pub struct ResidencyStore {
    device: Rc<Device>,
    programs: Rc<crate::native::AttestedPrograms>,
    execution: ExecutionPlan,
    domain: ResourceDomainId,
    resident: Imports,
    /// Whose import the store makes now: the target's until an optional
    /// component's loader takes it.
    importer: Importer,
    import_report: ImportReport,
    import_progress: Option<ImportProgress>,
    /// Where the rows steps name of streamed tables are kept, when they are.
    kept_table_rows: Option<std::path::PathBuf>,
    /// What the job stored of the bank's CPU sites.
    cpu_site: crate::assessment::StoredCpuSite,
    /// The device ledgers of this store's load scope: single source of truth
    /// for both the scope's [`crate::memory::ledger::Changes`] coordinator and
    /// post-load operations (thread ownership, deferred host-tier backing,
    /// bank settling/reclaim, reconciled memory observation).
    ledgers: crate::memory::ledger::DeviceLedgers,
    /// The claim to a linked host tier's load-time slots, which the bank
    /// allocates as each backs from its open: held exactly where the plan's
    /// bank has host slots ([`crate::memory::ledger::DeviceLedgers::host_backing`]),
    /// split from the target import's claim as the store is made for it.
    host_backing: Option<crate::memory::ledger::Claim>,
    /// The target import's transient upload window, when claimed apart from
    /// `weights`: temporary import workspaces charge here so their drops
    /// never resize `weights`.
    upload: RefCell<Option<crate::memory::ledger::Held>>,
    /// The load's granule pools (`experts::LoadPools`): the state's, which
    /// its whole stored tables lie in, the bank's records pool, which its
    /// records and banked tables claim from, and a linked host tier's.
    pools: crate::experts::LoadPools,
}

fn matches_planned_descriptor(weight: &WeightPlan, descriptor: &WeightDescriptor) -> bool {
    weight.descriptor == *descriptor
        || (!weight.slice.is_full()
            && weight.descriptor.name == descriptor.name
            && weight.shape == descriptor.shape
            && weight.descriptor.transforms == descriptor.transforms)
}

impl ResidencyStore {
    /// The store of a load's target import: `weights` is the import's claim
    /// on `ledgers`, which the tier of the plan's bank takes its backing
    /// from and its pooled record holdings split from, so non-pooled imports
    /// never consume the bank's record reserve.
    pub fn for_target(
        device: Rc<Device>,
        programs: Rc<crate::native::AttestedPrograms>,
        execution: ExecutionPlan,
        domain: ResourceDomainId,
        ledgers: &crate::memory::ledger::DeviceLedgers,
        weights: &mut crate::memory::ledger::Held,
        pools: crate::experts::LoadPools,
    ) -> Result<Self, WeightImportError> {
        // Elastic host-tier slots are never pre-claimed during `BankPhase::Loading`:
        // `ExpertBank::begin_host_backing()` is the single post-seal owner that
        // claims, opens, and backs host-tier slots after `seal_load(LoadComplete)`.
        ledgers.split_records(weights, execution.load()).map_err(invalid)?;
        Self::make(
            device,
            programs,
            execution,
            domain,
            ledgers.clone(),
            None,
            pools,
        )
    }

    /// Construct a target residency store for a target without an open expert
    /// bank (either whole-resident non-banked targets or the first phase of a
    /// two-phase streamed-bank import: `load_target_without_bank` ->
    /// `release_upload` -> `prepare_target_bank` -> `open_target_bank`).
    pub fn for_target_without_bank(
        device: Rc<Device>,
        programs: Rc<crate::native::AttestedPrograms>,
        execution: ExecutionPlan,
        domain: ResourceDomainId,
        ledgers: &crate::memory::ledger::DeviceLedgers,
        pools: crate::experts::LoadPools,
    ) -> Result<Self, WeightImportError> {
        Self::make(
            device,
            programs,
            execution,
            domain,
            ledgers.clone(),
            None,
            pools,
        )
    }

    /// Charge temporary import workspaces to `upload` while importing weights.
    pub fn with_upload(&mut self, upload: crate::memory::ledger::Held) {
        let slot = self.upload.get_mut();
        assert!(slot.is_none(), "invariant violated: an upload window is already attached");
        *slot = Some(upload);
    }

    /// Release the import's upload window once the import ends.
    pub fn release_upload(&mut self) {
        drop(self.upload.get_mut().take());
    }

    /// Split an already-claimed expert bank's record claims out of `weights`
    /// after staged front-weight preloading and remaining target weight claim.
    pub fn split_bank_records(
        &self,
        weights: &mut crate::memory::ledger::Held,
    ) -> Result<(), WeightImportError> {
        self.ledgers
            .split_records(weights, self.execution.load())
            .map_err(invalid)
    }

    fn import_planned_weight(
        &mut self,
        charges: &seismic::Charges,
        definition: &magnitude_family_contracts::ModelDefinition,
        package: &magnitude_artifacts::Package,
        weight: &WeightPlan,
    ) -> Result<(), crate::ResidencyError> {
        let artifact = match weight.component.kind {
            crate::ArtifactComponentKind::Target => package.target(),
            crate::ArtifactComponentKind::Draft => package
                .draft()
                .ok_or_else(|| invalid("draft weight planned without the draft component"))
                .map_err(crate::ResidencyError::from)?,
            crate::ArtifactComponentKind::Projector => {
                return Err(crate::ResidencyError::from(invalid(
                    "a target or draft load plans a projector weight",
                )));
            }
        };
        let activation = crate::resident_weights::activation_dtype(definition.decoder.activation_dtype);
        let target = weight.resident.dtype().unwrap_or(activation);
        self.import_gguf(charges, artifact, &weight.descriptor, target)
            .map(|_| ())
            .map_err(crate::ResidencyError::from)
    }

    /// Pre-import one whole-device target or draft weight ahead of the main
    /// sequential import pass using its own transient `upload` window,
    /// releasing `upload` immediately before returning.
    pub fn preload_weight(
        &mut self,
        charges: &seismic::Charges,
        upload: crate::memory::ledger::Held,
        definition: &magnitude_family_contracts::ModelDefinition,
        package: &magnitude_artifacts::Package,
        weight: &WeightPlan,
    ) -> Result<(), crate::ResidencyError> {
        self.with_upload(upload);
        let result = self.import_planned_weight(charges, definition, package, weight);
        self.release_upload();
        result
    }

    /// The store of an optional component that opens no expert bank (e.g., the
    /// vision tower): its plan strips any expert bank, while retaining
    /// `ledgers` so every store and component loader shares one ledger scope.
    pub fn for_component(
        device: Rc<Device>,
        programs: Rc<crate::native::AttestedPrograms>,
        execution: ExecutionPlan,
        domain: ResourceDomainId,
        ledgers: &crate::memory::ledger::DeviceLedgers,
        pools: crate::experts::LoadPools,
    ) -> Result<Self, WeightImportError> {
        Self::make(device, programs, execution.without_expert_bank(), domain, ledgers.clone(), None, pools)
    }

    #[allow(clippy::too_many_arguments)]
    fn make(
        device: Rc<Device>,
        programs: Rc<crate::native::AttestedPrograms>,
        execution: ExecutionPlan,
        domain: ResourceDomainId,
        ledgers: crate::memory::ledger::DeviceLedgers,
        host_backing: Option<crate::memory::ledger::Claim>,
        pools: crate::experts::LoadPools,
    ) -> Result<Self, WeightImportError> {
        if !programs.belongs_to(&device)
            || execution.device().backend() != device.backend()
            || execution.device().name() != device.info().name()
        {
            return Err(invalid(
                "attested programs, selected plan, and residency device differ",
            ));
        }
        Ok(Self {
            device,
            programs,
            execution,
            domain,
            resident: Imports::default(),
            importer: Importer::Target,
            import_report: ImportReport::default(),
            import_progress: None,
            kept_table_rows: None,
            cpu_site: Default::default(),
            ledgers,
            host_backing,
            upload: RefCell::new(None),
            pools,
        })
    }

    /// Cache a completed import, counting it toward the import in progress.
    /// The weight is resident either way; a refusal stops the import after it.
    fn publish(
        &mut self,
        key: ResidencyKey,
        weight: ResidentWeight,
    ) -> Result<(), WeightImportError> {
        let bytes = self.resident.insert(key, weight, self.importer);
        self.imported(bytes)
    }

    /// Count `storage_bytes` toward the import in progress.
    fn imported(&mut self, storage_bytes: u64) -> Result<(), WeightImportError> {
        if let Some(progress) = &mut self.import_progress {
            // Planned and allocated storage agree; the bound keeps a
            // disagreement from reporting past completion.
            progress.completed = progress
                .completed
                .saturating_add(storage_bytes)
                .min(progress.total);
            (progress.observer)(progress.completed, progress.total);
        }
        Ok(())
    }

    pub fn device(&self) -> &Device {
        &self.device
    }
    pub fn belongs_to(&self, device: &Device) -> bool {
        self.device.info().id() == device.info().id()
    }
    pub fn len(&self) -> usize {
        self.resident.len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The cache this store imports into.
    pub(crate) fn imports(&self) -> Imports {
        self.resident.clone()
    }

    /// Device ledgers of this store's load scope.
    pub(crate) fn ledgers(&self) -> &crate::memory::ledger::DeviceLedgers {
        &self.ledgers
    }

    pub(crate) fn sharded_state_pools(&self) -> Option<magnitude_state::StatePools> {
        self.pools
            .sharded_growing_state
            .then(|| self.pools.state_pools())
    }

    /// Changes coordinator of this store's ledgers' scope.
    pub(crate) fn changes(&self) -> &std::sync::Arc<crate::memory::ledger::Changes> {
        self.ledgers.changes()
    }

    pub fn import_report(&self) -> ImportReport {
        self.import_report
    }

    /// Keep the rows steps name of this store's streamed tables in
    /// `directory`, a file per table, for the next time each is served.
    /// Open the bank's CPU sites by what the job stored.
    pub fn keep_cpu_site(&mut self, cpu_site: crate::assessment::StoredCpuSite) {
        self.cpu_site = cpu_site;
    }

    pub fn keep_table_rows(&mut self, directory: std::path::PathBuf) {
        self.kept_table_rows = Some(directory);
    }

    /// The resident weight of `descriptor` when its plan streams it
    /// (`WeightPlan::streamed`): a streamed table is not imported. Its
    /// device table is made and seeded the first time a reader asks for the
    /// weight, and shared by every reader after.
    fn streamed(
        &mut self,
        charges: &seismic::Charges,
        artifact: &GgufArtifact,
        descriptor: &WeightDescriptor,
    ) -> Result<Option<ResidentWeight>, WeightImportError> {
        let Some(plan) = self
            .execution
            .weights()
            .find(|weight| {
                weight.component.identity == artifact.identity()
                    && matches_planned_descriptor(weight, descriptor)
                    && weight.streamed().is_some()
            })
            .cloned()
        else {
            return Ok(None);
        };
        let banked = self
            .execution
            .load()
            .expert_bank()
            .is_some_and(|bank| bank.tables.iter().any(|table| table.has_role(plan.role)));
        let key = ResidencyKey::for_plan(&plan, banked);
        if let Some(weight) = self.resident.get(&key) {
            return Ok(Some(weight));
        }
        let weight = match plan.stored_in_slots() {
            false => {
                ResidentWeight::streamed(descriptor.clone(), self.stream_table(charges, artifact, &plan)?)
            }
            true => ResidentWeight::stored(descriptor.clone(), self.store_table(charges, artifact, &plan)?),
        };
        // The plan charged the slots (their table too), the directory and
        // the staging.
        let planned = self.execution.load().weight_storage_bytes(&plan).map_err(invalid)?;
        if weight.storage_bytes() != planned {
            return Err(invalid(format!(
                "streamed table {:?} allocates {} bytes but its plan charged {planned}",
                descriptor.name,
                weight.storage_bytes()
            )));
        }
        self.publish(key, weight.clone())?;
        Ok(Some(weight))
    }

    /// The device table of the streamed gathered table `plan`, its slots
    /// filled with the rows worth holding before any step names one.
    fn stream_table(
        &self,
        charges: &seismic::Charges,
        artifact: &GgufArtifact,
        plan: &WeightPlan,
    ) -> Result<Rc<DeviceTable>, WeightImportError> {
        let streamed = plan
            .streamed()
            .ok_or_else(|| invalid("a weight held whole has no device table"))?;
        let crate::planning::TableFill::Imported(flights) = streamed.fill else {
            return Err(invalid("a stored table has no device table"));
        };
        let stored = Stored::from_gguf(artifact, &plan.descriptor)
            .map_err(|error| invalid(error.to_string()))?;
        let table = crate::host_tables::HostTable::open(&stored)
            .map_err(|error| invalid(error.to_string()))?;
        // The kept rows are the table's in this artifact file, by where it
        // lies there, in these slots.
        let kept = self
            .kept_table_rows
            .as_ref()
            .map(|directory| {
                let (source, offset, length) = stored.file_range();
                KeptRows::of(
                    directory,
                    &format!(
                        "{}\n{offset}\n{length}\n{:?}\n{:?}",
                        source.path().display(),
                        plan.resident,
                        plan.shape
                    ),
                )
            })
            .transpose()
            .map_err(|error| invalid(error.to_string()))?;
        let table = DeviceTable::new(
            charges,
            plan.resident,
            table.source(),
            streamed.table_rows,
            &plan.shape[1..],
            plan.shape[0] - streamed.landing_rows,
            streamed.landing_rows,
            streamed.staging_rows,
            flights,
            streamed.directory,
            Box::new(TileImport {
                import: self
                    .programs
                    .import_entry(plan)
                    .map_err(|error| invalid(error.to_string()))?,
                unallocating: seismic::Charges::none(&self.device),
                table,
            }),
            kept,
        )
        .map_err(invalid)?;
        match self.upload.borrow_mut().as_mut() {
            Some(upload) => upload.allocate(&self.device, |upload| table.seed(upload)),
            None => table.seed(charges),
        }
        .map_err(invalid)?;
        let table = Rc::new(table);
        crate::settle::owe(Rc::downgrade(&table));
        Ok(table)
    }

    /// The stored table of the streamed gathered table `plan`
    /// (`TableFill::Stored`), its slots holding the rows steps named when it
    /// was last served. Its rows are read from the artifact without the
    /// file cache, a range of each of its row tensors
    /// (`import_transforms::row_tensors`), each from the file that holds it.
    fn store_table(
        &self,
        charges: &seismic::Charges,
        artifact: &GgufArtifact,
        plan: &WeightPlan,
    ) -> Result<Arc<StoredTable>, WeightImportError> {
        let streamed = plan
            .streamed()
            .ok_or_else(|| invalid("a weight held whole has no stored table"))?;
        let names = crate::import_transforms::row_tensors(&plan.descriptor);
        let tensors = names.iter().map(|name| artifact.tensor(name)).collect::<Result<Vec<_>, _>>()?;
        let row_bytes = plan
            .upload
            .canonical_byte_len(&[1, plan.table_width()])
            .map_err(|error| invalid(error.to_string()))?;
        let bytes = crate::planning::stored_row_ranges(
            &names.iter().zip(&tensors).map(|(name, tensor)| (*name, tensor.nbytes)).collect::<Vec<_>>(),
            streamed.table_rows,
            row_bytes,
        )
        .map_err(|error| invalid(format!("stored table {:?}: {error}", plan.descriptor.name)))?;
        // Every range's file, offset and bytes, which the rows kept are of.
        let kept = self
            .kept_table_rows
            .as_ref()
            .map(|directory| {
                let ranges = tensors
                    .iter()
                    .zip(&bytes)
                    .map(|(tensor, bytes)| format!("{}\n{}\n{bytes}\n", tensor.source.path().display(), tensor.offset))
                    .collect::<String>();
                KeptRows::of(directory, &format!("{ranges}{:?}\n{:?}", plan.resident, plan.shape))
            })
            .transpose()
            .map_err(|error| invalid(error.to_string()))?;
        let [records, record_rows, width] = plan.shape[..] else {
            return Err(invalid(format!("stored table {:?} is not records of rows", plan.descriptor.name)));
        };
        // A table the expert bank holds is reserved, resized as the bank's
        // one owner prices it (`ExpertBankPlan::tables`).
        let bank = self.execution.load().expert_bank();
        let banked = bank.is_some_and(|bank| bank.tables.iter().any(|table| table.has_role(plan.role)));
        let slots = match banked {
            true => {
                let bank = bank.expect("a banked table belongs to a bank");
                let pool = self.pools.table_pool(bank).expect("invariant violated: a banked table's load opens its records pool");
                crate::stored_table::StoredSlots::Banked { pool, records, record_rows }
            }
            false => crate::stored_table::StoredSlots::Whole { pool: self.pools.state.clone(), records, record_rows },
        };
        // A step waits on the rows its lookups name: one head's rows of a
        // step, each its ranges in their files, are the table's urgent
        // request (the ranges of one file are its parts).
        let ranges = tensors
            .iter()
            .zip(&bytes)
            .map(|(tensor, &range)| {
                let parts = tensors
                    .iter()
                    .zip(&bytes)
                    .filter(|(other, _)| Arc::ptr_eq(&other.source, &tensor.source))
                    .map(|(_, bytes)| *bytes)
                    .collect();
                let urgent = seismic_io::Urgent { parts, records: magnitude_batching::MAX_CLASS_ROWS as u64 };
                Ok(crate::stored_table::RowRange {
                    source: seismic_io::Reader::of_urgent(&*tensor.source, seismic_io::CachePolicy::Cached, &urgent)?,
                    first: tensor.offset,
                    bytes: usize::try_from(range).map_err(|_| invalid("a table row's range exceeds the host address range"))?,
                })
            })
            .collect::<Result<Vec<_>, WeightImportError>>()?;
        let table = StoredTable::new(
            charges,
            &plan.descriptor,
            plan.upload,
            plan.resident,
            streamed.table_rows,
            width,
            slots,
            streamed.directory,
            ranges,
            kept,
        )
        .map_err(invalid)?;
        table.seed().map_err(invalid)?;
        let table = Arc::new(table);
        crate::settle::owe_shared(Arc::downgrade(&table));
        Ok(table)
    }

    /// The load's expert bank (`ExpertBankPlan`), allocated over the files
    /// `artifact` stores its experts in, empty or, holding every expert,
    /// imported whole, and counted toward the import in progress; `None` of
    /// a load without one.
    pub(crate) fn open_expert_bank(
        &mut self,
        charges: &seismic::Charges,
        artifact: &GgufArtifact,
        draft: Option<&GgufArtifact>,
    ) -> Result<Option<Arc<crate::experts::ExpertBank>>, WeightImportError> {
        self.open_expert_bank_with_placement(charges, artifact, draft, true)
    }

    pub(crate) fn open_expert_bank_with_placement(
        &mut self,
        charges: &seismic::Charges,
        artifact: &GgufArtifact,
        draft: Option<&GgufArtifact>,
        place_process: bool,
    ) -> Result<Option<Arc<crate::experts::ExpertBank>>, WeightImportError> {
        let Some(plan) = self.execution.load().expert_bank() else {
            return Ok(None);
        };
        // The bank allocates its plan's layout, which the plan charges.
        let sites = self.programs.expert_bank_sites(plan).map_err(invalid)?;
        let rounds = if plan.prefill_gpu_rounds() {
            Some(self.programs.expert_bank_rounds(plan).map_err(invalid)?)
        } else {
            None
        };
        // Each streamed layer's bank lines, which the bank completes with its
        // CPU pool's and landings' (`ExpertBank::lines`); the load's pricing
        // adds what the measurement job stored (`assessment::host_lines`).
        let lines = crate::assessment::BankLines::of_bank(plan).map_err(|error| invalid(error.to_string()))?;
        let load = self.execution.load();
        let expert_output_norms: Vec<Option<Arc<[f32]>>> = sites
            .iter()
            .enumerate()
            .map(|(index, site)| {
                if site.as_ref().and_then(|s| s.form.expert_output_norm).is_none() {
                    return Ok(None);
                }
                let scope = plan.layers()[index].scope;
                let role = WeightRole {
                    scope,
                    kind: magnitude_family_contracts::WeightKind::ExpertOutputNorm,
                };
                let weight = load
                    .weights()
                    .find(|weight| weight.role == role)
                    .ok_or_else(|| invalid(format!("streamed layer {index}'s CPU site has expert_output_norm without a planned weight")))?;
                let source_artifact =
                    crate::planning::banked_weight_artifact(weight, artifact, draft)
                        .map_err(invalid)?;
                read_expert_output_norm(source_artifact, weight).map(Some)
            })
            .collect::<Result<Vec<_>, WeightImportError>>()?;
        let home_importer = if plan.may_hold_homes() {
            let stack_count = plan.layers().stack_representatives().len();
            let mut stacks = Vec::with_capacity(stack_count);
            for stack_id in 0..stack_count {
                let rep_layer = plan.stack_representative(stack_id);
                let layer = &plan.layers()[rep_layer];
                let group = layer.group;
                let home = plan.home(rep_layer);
                let mut regions = Vec::new();
                for (kind, weight) in layer.resident.iter() {
                    let region = plan
                        .regions(group)
                        .iter()
                        .position(|(of, _)| *of == kind)
                        .ok_or_else(|| invalid("a home record of a tensor its group's regions lack"))?;
                    let entry = self
                        .programs
                        .import_entry(weight)
                        .map_err(|error| invalid(error.to_string()))?;
                    let source_artifact =
                        crate::planning::banked_weight_artifact(weight, artifact, draft)
                            .map_err(invalid)?;
                    let stored = Stored::from_gguf(source_artifact, &weight.descriptor)
                        .map_err(|error| invalid(error.to_string()))?;
                    regions.push(crate::experts::HomeRegionImport {
                        region,
                        weight: weight.clone(),
                        stored,
                        entry,
                    });
                }
                stacks.push(crate::experts::HomeStackImport {
                    group,
                    rep_layer,
                    home,
                    regions,
                });
            }
            Some(Arc::new(crate::experts::HomeImporter { stacks }))
        } else {
            None
        };
        let bank = crate::experts::ExpertBank::open_with_placement(
            charges,
            plan,
            artifact,
            draft,
            &sites,
            &expert_output_norms,
            rounds.as_deref(),
            lines,
            &self.cpu_site,
            self.pools.clone(),
            (self.changes().clone(), self.host_backing.take()),
            place_process,
            home_importer,
        )?;
        // Each stack through the entry a resident load imports it with, from
        // a read around the file cache: no expert byte stays in it. For an
        // elastic bank that grew whole after `release_upload()` (`!plan.resident`),
        // import in bounded chunks so temporary upload memory stays small.
        if plan.whole() {
            let upload_store = self
                .ledgers
                .of_contract(&self.device, seismic::Contract::Upload)
                .store();
            bank.import_whole(&mut |weight, records, record_at| -> Result<(), WeightImportError> {
                let entry = self
                    .programs
                    .import_entry(weight)
                    .map_err(|error| invalid(error.to_string()))?;
                let source_artifact =
                    crate::planning::banked_weight_artifact(weight, artifact, draft)
                        .map_err(invalid)?;
                let stored = Stored::from_gguf(source_artifact, &weight.descriptor)?;
                let upload_bytes = weight.source_bytes.max(stored.source_bytes());
                let import_with = |upload_charges: &seismic::Charges,
                                   upload_cap: Option<u64>|
                 -> Result<(), WeightImportError> {
                    if plan.resident && upload_cap.is_none_or(|cap| upload_bytes <= cap) {
                        let source = crate::resources::filled_import(weight, &stored, upload_charges)?;
                        if entry.writes_records() {
                            crate::programs::native_import::import_into(
                                &entry,
                                upload_charges,
                                &source,
                                records,
                                None,
                            )
                            .map_err(WeightImportError::Submit)
                        } else {
                            crate::programs::native_import::import_records(
                                &entry,
                                upload_charges,
                                &source,
                                records.extents(),
                                record_at,
                            )
                            .map_err(WeightImportError::Submit)
                        }
                    } else {
                        crate::programs::native_import::import_whole_bounded(
                            &entry,
                            upload_charges,
                            weight,
                            &stored,
                            records,
                            record_at,
                        )
                    }
                };
                match self.upload.borrow_mut().as_mut() {
                    Some(upload) => {
                        let upload_cap = upload.bytes_in(&upload_store);
                        upload.allocate(&self.device, |upload_charges| {
                            import_with(upload_charges, Some(upload_cap))
                        })
                    }
                    None => import_with(charges, None),
                }
            })?;
        }
        self.imported(plan.bytes().map_err(invalid)?)?;
        Ok(Some(bank))
    }

    /// The imported physical view selected for an explicit semantic weight role.
    pub(crate) fn planned(&self, role: WeightRole) -> Option<&WeightPlan> {
        self.execution
            .load()
            .weights()
            .find(|weight| weight.role == role)
    }

    /// Imports a plane of a progressive weight (`ImportTransform::Progressive`):
    /// the host places it from the codes of the stored rows, and the device
    /// holds the placed bytes as they are.
    pub(crate) fn import_progressive(
        &mut self,
        charges: &seismic::Charges,
        artifact: &GgufArtifact,
        descriptor: &WeightDescriptor,
    ) -> Result<ResidentWeight, WeightImportError> {
        let planned = self
            .execution
            .weights()
            .find(|weight| {
                weight.component.identity == artifact.identity()
                    && matches_planned_descriptor(weight, descriptor)
            })
            .cloned()
            .ok_or_else(|| {
                invalid(format!(
                    "weight {:?} is absent from the admitted WeightPlan",
                    descriptor.name
                ))
            })?;
        if !planned.placed_on_host() || planned.upload != planned.resident {
            return Err(invalid(format!(
                "weight {:?} is not a progressive plane",
                descriptor.name
            )));
        }
        let key = ResidencyKey::for_plan(&planned, false);
        if let Some(weight) = self.resident.get(&key) {
            return Ok(weight);
        }
        let source = ImportArtifactTensor::from_gguf(artifact, &planned.descriptor)?;
        let stored = source.stored();
        let bytes = crate::programs::native_import::stored_source_bytes(stored)
            .map_err(|error| invalid(error.to_string()))?;
        let bytes = crate::import_transforms::upload_bytes(&planned, stored, bytes)
            .map_err(invalid)?;
        let tensor = Tensor::from_host(charges, planned.resident, &planned.shape, &bytes)
            .map_err(|error| WeightImportError::allocating(seismic::Contract::DeviceOnly, &error))?;
        let weight = ResidentWeight {
            descriptor: descriptor.clone(),
            tensor,
            scale: None,
            bound: None,
            table: ResidentTable::whole(),
        };
        self.publish(key, weight.clone())?;
        Ok(weight)
    }

    /// Imports a weight into the element its admitted plan chose (dense or
    /// packed).
    pub(crate) fn import_gguf_planned(
        &mut self,
        charges: &seismic::Charges,
        artifact: &GgufArtifact,
        descriptor: &WeightDescriptor,
    ) -> Result<ResidentWeight, WeightImportError> {
        let planned = self
            .execution
            .weights()
            .find(|weight| {
                weight.component.identity == artifact.identity()
                    && matches_planned_descriptor(weight, descriptor)
            })
            .ok_or_else(|| {
                invalid(format!(
                    "weight {:?} is absent from the admitted WeightPlan",
                    descriptor.name
                ))
            })?;
        // Packed resident elements ignore the dense `target` dtype in
        // `prepare_gguf`; `DType::F32` satisfies `validate_request`.
        let target = planned.resident.dtype().unwrap_or(DType::F32);
        self.import_gguf(charges, artifact, descriptor, target)
    }

    pub(crate) fn import_gguf(
        &mut self,
        charges: &seismic::Charges,
        artifact: &GgufArtifact,
        descriptor: &WeightDescriptor,
        target: DType,
    ) -> Result<ResidentWeight, WeightImportError> {
        if let Some(weight) = self.streamed(charges, artifact, descriptor)? {
            return Ok(weight);
        }
        let (key, descriptor, scale, launch, mut program) =
            match self.prepare_gguf(charges, artifact, descriptor, target)? {
                ImportPreparation::Resident(weight) => return Ok(weight),
                ImportPreparation::Pending {
                    key,
                    descriptor,
                    scale,
                    launch,
                    program,
                } => (key, descriptor, scale, launch, program),
            };
        let submission = program
            .submit(charges, launch)
            .map_err(|(error, _launch)| WeightImportError::Submit(error))?;
        let completed = submission.finish().map_err(WeightImportError::Completion)?;
        let (_, destination) = completed.into_parts();
        let (tensor, bound) = destination.into_parts();
        let weight = ResidentWeight {
            descriptor,
            tensor,
            scale,
            bound,
            table: ResidentTable::whole(),
        };
        self.publish(key, weight.clone())?;
        Ok(weight)
    }

    fn prepare_gguf(
        &self,
        charges: &seismic::Charges,
        artifact: &GgufArtifact,
        descriptor: &WeightDescriptor,
        target: DType,
    ) -> Result<ImportPreparation, WeightImportError> {
        let planned = self
            .execution
            .weights()
            .find(|weight| {
                weight.component.identity == artifact.identity()
                    && matches_planned_descriptor(weight, descriptor)
            })
            .cloned()
            .ok_or_else(|| {
                invalid(format!(
                    "weight {:?} is absent from the admitted WeightPlan",
                    descriptor.name
                ))
            })?;
        if planned
            .resident
            .dtype()
            .is_some_and(|dtype| dtype != target)
        {
            return Err(invalid(format!(
                "weight {:?} import differs from the admitted WeightPlan",
                descriptor.name
            )));
        }
        let source = ImportArtifactTensor::from_gguf(artifact, &planned.descriptor)?;
        let stored = source.stored();
        validate_request(&planned.descriptor, stored, target)?;
        let actual_source = stored
            .source_element()
            .ok_or_else(|| invalid("unsupported source representation"))?;
        let layout = crate::resident_layout(
            self.execution.policy().path(),
            self.execution.device().backend(),
        );
        // The plan dequantizes a packed weight on the host when its kernels
        // read dense weights only: it uploads F32 and becomes dense. A
        // shortlist projection quantizes the target output to `gguf_q2_0` on
        // the host and repacks it into `q2g64` via the standard importer.
        let dequantized = planned.upload != planned.source;
        let (upload, actual_resident) = if descriptor.is_shortlist() {
            let shortlist = crate::shortlist::upload_element();
            (
                shortlist,
                crate::planning::resident_storage(
                    shortlist,
                    magnitude_family_contracts::ScaledActivations::Rounded,
                    target,
                    layout,
                )
                .ok_or_else(|| invalid("unsupported shortlist resident representation"))?,
            )
        } else if descriptor.is_draft_q4_0() {
            let q4 = crate::shortlist::q4_0_upload_element();
            (
                q4,
                crate::planning::resident_storage(
                    q4,
                    magnitude_family_contracts::ScaledActivations::Rounded,
                    target,
                    layout,
                )
                .ok_or_else(|| invalid("unsupported draft q4_0 resident representation"))?,
            )
        } else if descriptor.is_draft_q8_0() {
            let q8 = crate::shortlist::q8_0_upload_element();
            (
                q8,
                crate::planning::resident_storage(
                    q8,
                    magnitude_family_contracts::ScaledActivations::Rounded,
                    target,
                    layout,
                )
                .ok_or_else(|| invalid("unsupported draft q8_0 resident representation"))?,
            )
        } else if crate::import_transforms::produces_f32(descriptor) {
            (Element::f32(), Element::dense(target))
        } else {
            match stored {
                Stored::Dense { .. } => (actual_source, Element::dense(target)),
                Stored::GgmlBlocks { .. } if dequantized => (Element::f32(), Element::dense(target)),
                Stored::GgmlBlocks { .. } => (
                    actual_source,
                    crate::planning::resident_storage(
                        actual_source,
                        crate::planning::resident_activations(planned.role.kind, descriptor),
                        target,
                        layout,
                    )
                    .ok_or_else(|| invalid("unsupported packed resident representation"))?,
                ),
            }
        };
        // The importer uploads the transformed (or sliced) source: its logical
        // shape in the upload representation.
        let upload_shape = if planned.slice.is_full() {
            descriptor.shape.as_slice()
        } else {
            planned.shape.as_slice()
        };
        let uploaded = upload
            .canonical_byte_len(upload_shape)
            .map_err(|error| invalid(error.to_string()))?;
        if planned.source != actual_source
            || planned.upload != upload
            || planned.resident != actual_resident
            || planned.source_bytes != uploaded
        {
            return Err(invalid(format!(
                "weight {:?} representation differs from the admitted WeightPlan",
                descriptor.name
            )));
        }
        let key = ResidencyKey::for_plan(&planned, false);
        if let Some(weight) = self.resident.get(&key) {
            let matches_sliced_preload = !planned.slice.is_full()
                && weight.descriptor() == &planned.descriptor
                && matches_planned_descriptor(&planned, descriptor);
            if weight.descriptor() != descriptor && !matches_sliced_preload {
                return Err(invalid(
                    "resident tensor has a conflicting logical descriptor",
                ));
            }
            return Ok(ImportPreparation::Resident(weight));
        }
        let tensor = if self.device.backend() == seismic::BackendName::Metal {
            // SAFETY: the attested import's only result is this tensor. Both
            // Metal import kernels write every physical byte, including the
            // packed layout's row and plane padding, before submission returns.
            unsafe { Tensor::uninitialized(charges, planned.resident, &planned.shape) }
        } else {
            Tensor::zeros(charges, planned.resident, &planned.shape)
        }
        .map_err(|error| WeightImportError::allocating(seismic::Contract::DeviceOnly, &error))?;
        let destination = ResidentWeightSlot::new(&planned, charges, tensor)
            .map_err(WeightImportError::Invariant)?;
        let allocate_workspace = |charges: &seismic::Charges| {
            ResourceAllocator::import_workspace(
                &self.execution,
                &planned,
                charges,
                self.domain.clone(),
            )
        };
        let workspace = match self.upload.borrow_mut().as_mut() {
            Some(upload) => upload.allocate(&self.device, allocate_workspace),
            None => allocate_workspace(charges),
        }
        .map_err(|error| WeightImportError::of_allocation(seismic::Contract::DeviceOnly, error))?;
        let launch = ValidatedImportLaunch::new(
            ImportLaunchInputs::new(planned.clone(), source, workspace, destination),
            &self.domain,
        )
        .map_err(|(_, error)| WeightImportError::Invariant(error))?;
        let program = self
            .programs
            .bind_import(&planned)
            .map_err(WeightImportError::Attestation)?;
        let scale = planned
            .scale
            .as_ref()
            .map(|scale| import_scale_sliced(charges, artifact, scale, &planned.slice))
            .transpose()?;
        Ok(ImportPreparation::Pending {
            key,
            descriptor: descriptor.clone(),
            scale,
            launch,
            program,
        })
    }

    /// Preload `weights` from the component each is stored in: a target
    /// load's weights include a separate draft's fusion (stored in the
    /// draft), and a separate draft's include nothing of the projector.
    fn preload_components(
        &mut self,
        charges: &seismic::Charges,
        package: &magnitude_artifacts::Package,
        weights: &[WeightPlan],
        activation: DType,
    ) -> Result<(), WeightImportError> {
        use crate::ArtifactComponentKind;
        let mut target = Vec::new();
        let mut draft = Vec::new();
        for weight in weights {
            match weight.component.kind {
                ArtifactComponentKind::Target => target.push(weight.clone()),
                ArtifactComponentKind::Draft => draft.push(weight.clone()),
                ArtifactComponentKind::Projector => {
                    return Err(invalid("a target or draft load plans a projector weight"));
                }
            }
        }
        self.preload_component(charges, package.target(), &target, activation)?;
        if !draft.is_empty() {
            let artifact = package
                .draft()
                .ok_or_else(|| invalid("draft weights planned without the draft component"))?;
            self.preload_component(charges, artifact, &draft, activation)?;
        }
        Ok(())
    }

    /// Import one component in source-file order. Whole adjacent tensors
    /// share one ordered native submission, their staged sources together
    /// within the import bound. Semantic
    /// assembly below then reads the completed weights from the sole cache.
    fn preload_component(
        &mut self,
        charges: &seismic::Charges,
        artifact: &GgufArtifact,
        weights: &[WeightPlan],
        activation: DType,
    ) -> Result<(), WeightImportError> {
        if self.device.backend() != seismic::BackendName::Metal || weights.is_empty() {
            return Ok(());
        }
        let ordered: Vec<_> = OrderedImport::of(artifact, weights, activation)?
            .into_iter()
            .filter(|item| {
                let key = ResidencyKey::for_plan(&item.plan, false);
                self.resident.get(&key).is_none()
            })
            .collect();
        if ordered.is_empty() {
            return Ok(());
        }
        // The same source bound drives admission and batching. Whole
        // streamed tables, banked expert stacks, and weights already resident
        // from the target never enlarge this bound.
        let imports = ImportPlan::new(ordered.iter().map(|item| &item.plan));
        let mut report = ImportReport::default();
        // Measurement only: timed Metal encoders change the device path, so
        // these numbers attribute work but are not production load timings.
        let trace_batch = std::env::var("MAGNITUDE_TRACE_IMPORT_BATCH")
            .ok()
            .and_then(|value| value.parse::<usize>().ok());
        let mut first = 0;
        while first < ordered.len() {
            let batch_len = imports
                .batch(ordered[first..].iter().map(|item| (item.file(), item.plan.source_bytes)))
                .expect("the remaining import sources are nonempty");
            let last = first + batch_len;
            report.batches += 1;
            let mut batch = NativeTensorBatch::new(charges);
            let mut pending = Vec::new();
            let mut traced_weights = Vec::new();
            let preparing = Instant::now();
            for item in &ordered[first..last] {
                match self.prepare_gguf(charges, artifact, &item.plan.descriptor, item.target)? {
                    ImportPreparation::Resident(_) => {}
                    ImportPreparation::Pending {
                        key,
                        descriptor,
                        scale,
                        launch,
                        program,
                    } => {
                        let launch = program
                            .enqueue(&mut batch, launch)
                            .map_err(|(error, _)| WeightImportError::Submit(error))?;
                        if trace_batch == Some(report.batches - 1) {
                            traced_weights.push((
                                item.plan.descriptor.name.clone(),
                                item.plan.source.name().to_owned(),
                                item.plan.source_bytes,
                            ));
                        }
                        pending.push((key, descriptor, scale, launch));
                    }
                }
            }
            report.preparing += preparing.elapsed();
            if !pending.is_empty() {
                report.weights += pending.len();
                let trace = if trace_batch == Some(report.batches - 1) {
                    match self.device.trace_submissions(TraceDetail::Launches) {
                        Ok(trace) => Some(trace),
                        Err(error) => {
                            eprintln!("magnitude-engine: import trace unavailable: {error}");
                            None
                        }
                    }
                } else {
                    None
                };
                let submitting = Instant::now();
                let completion = batch.submit().map_err(|error| {
                    WeightImportError::Submit(SubmitError::Device(crate::DeviceError::Execution(
                        error.to_string(),
                    )))
                })?;
                report.submitting += submitting.elapsed();
                let waiting = Instant::now();
                completion.wait().map_err(|error| {
                    WeightImportError::Completion(crate::DeviceError::Execution(error.to_string()))
                })?;
                report.waiting += waiting.elapsed();
                if let Some(trace) = trace {
                    match trace.collect() {
                        Ok(submissions) => {
                            report_timed_import(report.batches - 1, &traced_weights, &submissions)
                        }
                        Err(error) => eprintln!("magnitude-engine: import trace failed: {error}"),
                    }
                }
                let publishing = Instant::now();
                for (key, descriptor, scale, launch) in pending {
                    let (_, workspace, destination) = launch.into_submission_parts();
                    drop(workspace);
                    let (tensor, bound) = destination.into_parts();
                    self.publish(
                        key,
                        ResidentWeight {
                            descriptor,
                            tensor,
                            scale,
                            bound,
                            table: ResidentTable::whole(),
                        },
                    )?;
                }
                report.publishing += publishing.elapsed();
            }
            first = last;
        }
        self.import_report = report;
        Ok(())
    }

    /// The plan of the host table `descriptor` names, which the load streams.
    ///
    /// # Panics
    /// Where the load plans no such table: a model's host tables are its
    /// plan's.
    pub(crate) fn host_table(&self, descriptor: &magnitude_family_contracts::WeightDescriptor) -> &crate::HostTablePlan {
        self.execution
            .load()
            .host_tables()
            .iter()
            .find(|table| table.descriptor == *descriptor)
            .unwrap_or_else(|| panic!("invariant violated: the load plans no host table {:?}", descriptor.name))
    }

    /// Import the target, reporting its resident bytes to `observer` from
    /// none to all of them; its host tables' row caches charged to
    /// `host_tables`, the load's claim of them.
    pub fn load_target(
        &mut self,
        charges: &seismic::Charges,
        definition: &magnitude_family_contracts::ModelDefinition,
        package: &magnitude_artifacts::Package,
        host_tables: &crate::memory::ledger::Held,
        observer: ImportObserver,
    ) -> Result<crate::ResidentTarget, crate::ResidencyError> {
        self.load_target_inner(charges, definition, package, host_tables, observer, true, true, None)
    }

    /// Multi-GPU variant of [`Self::load_target`] allowing secondary ranks
    /// (`place_process = false`) to open their `ExpertBank` without reclaiming
    /// the process-wide CPU placement already held by rank 0.
    pub fn load_target_with_placement(
        &mut self,
        charges: &seismic::Charges,
        definition: &magnitude_family_contracts::ModelDefinition,
        package: &magnitude_artifacts::Package,
        host_tables: &crate::memory::ledger::Held,
        observer: ImportObserver,
        place_process: bool,
    ) -> Result<crate::ResidentTarget, crate::ResidencyError> {
        self.load_target_inner(charges, definition, package, host_tables, observer, true, place_process, None)
    }

    /// Import the target's non-banked weights without opening its expert bank.
    /// Used for streamed banks (`!bank.whole()`) so `release_upload()` frees
    /// `upload_window` before bank slots past floor are claimed and opened.
    pub fn load_target_without_bank(
        &mut self,
        charges: &seismic::Charges,
        definition: &magnitude_family_contracts::ModelDefinition,
        package: &magnitude_artifacts::Package,
        host_tables: &crate::memory::ledger::Held,
        observer: ImportObserver,
    ) -> Result<crate::ResidentTarget, crate::ResidencyError> {
        self.load_target_inner(charges, definition, package, host_tables, observer, false, true, None)
    }

    /// Same as [`Self::load_target_without_bank`], authorizing `ExpertOwned`
    /// local expert stack dimensions when `owned_experts` is `Some(owned.len())`.
    pub fn load_target_without_bank_for_owned_experts(
        &mut self,
        charges: &seismic::Charges,
        definition: &magnitude_family_contracts::ModelDefinition,
        package: &magnitude_artifacts::Package,
        host_tables: &crate::memory::ledger::Held,
        observer: ImportObserver,
        owned_experts: Option<u64>,
    ) -> Result<crate::ResidentTarget, crate::ResidencyError> {
        self.load_target_inner(
            charges,
            definition,
            package,
            host_tables,
            observer,
            false,
            true,
            owned_experts,
        )
    }

    fn load_target_inner(
        &mut self,
        charges: &seismic::Charges,
        definition: &magnitude_family_contracts::ModelDefinition,
        package: &magnitude_artifacts::Package,
        host_tables: &crate::memory::ledger::Held,
        mut observer: ImportObserver,
        open_bank: bool,
        place_process: bool,
        owned_experts: Option<u64>,
    ) -> Result<crate::ResidentTarget, crate::ResidencyError> {
        crate::resident_weights::validate_definition_package_for_owned(
            definition,
            package,
            owned_experts,
        )?;
        let weights = self.execution.load().target().to_vec();
        let mut storage = HashSet::new();
        let bank = if open_bank {
            self.execution
                .load()
                .expert_bank()
                .map_or(Ok(0), crate::ExpertBankPlan::charged_beyond_records)
        } else {
            Ok(0)
        };
        let total = weights
            .iter()
            .filter(|weight| storage.insert(weight.storage_identity()))
            .map(WeightPlan::storage_bytes)
            .chain([bank])
            .sum::<Result<u64, String>>()
            .map_err(crate::ResidencyError::Invalid)?;
        let mut completed = 0u64;
        let mut seen_completed = HashSet::new();
        for weight in &weights {
            if seen_completed.insert(weight.storage_identity())
                && self
                    .resident
                    .get(&ResidencyKey::for_plan(weight, false))
                    .is_some()
            {
                completed = completed.saturating_add(
                    weight.storage_bytes().map_err(crate::ResidencyError::Invalid)?,
                );
            }
        }
        observer(completed, total);
        self.import_progress = Some(ImportProgress {
            completed,
            total,
            observer,
        });
        // When no pre-sized tail `upload` window is attached (e.g. sharded
        // multi-GPU `load_sharded_rank` for P >= 2), import any scheduled front
        // weights one-by-one here before the rest of the target weights land so
        // physical VRAM matches `ModelLoadPlan::target_upload_peak_bytes()`.
        let front_result = if self.upload.borrow().is_none() {
            let front_weights: Result<Vec<_>, _> = self
                .execution
                .load()
                .target_front_weights()
                .map(|ws| ws.into_iter().cloned().collect())
                .map_err(crate::ResidencyError::Invalid);
            front_weights.and_then(|front_weights| {
                for weight in &front_weights {
                    self.import_planned_weight(charges, definition, package, weight)?;
                }
                Ok(())
            })
        } else {
            Ok(())
        };
        let target = front_result
            .and_then(|()| {
                self.preload_components(
                    charges,
                    package,
                    &weights,
                    crate::resident_weights::activation_dtype(definition.decoder.activation_dtype),
                )
                .map_err(crate::ResidencyError::from)
            })
            .and_then(|()| {
                crate::resident_weights::import_target(
                    definition,
                    package,
                    self,
                    charges,
                    host_tables,
                    open_bank,
                    place_process,
                )
            });
        let mut progress = self
            .import_progress
            .take()
            .expect("the target import owns its progress");
        if target.is_ok() && progress.completed < progress.total {
            (progress.observer)(progress.total, progress.total);
        }
        target
    }

    /// Open the target's streamed expert bank after `release_upload()` has
    /// freed `upload_window` and `bank_growth` has claimed slots past floor,
    /// attaching it to `target`.
    /// Split the streamed expert bank's pooled record and host-tier backing
    /// claims out of `bank_claim` (claimed after `release_upload()`) and
    /// install the sized `execution` plan before `open_target_bank`.
    /// When `floor_deferred` is `true` (`Placer::Tier`), `bank_claim` holds
    /// the entire bank; when `false` (`Placer::Bank`), `weights` already holds
    /// the floor records and `bank_claim` holds only growth above floor.
    pub fn prepare_target_bank(
        &mut self,
        ledgers: &crate::memory::ledger::DeviceLedgers,
        execution: ExecutionPlan,
        bank_claim: &mut crate::memory::ledger::Held,
        floor_deferred: bool,
    ) -> Result<(), crate::ResidencyError> {
        // Elastic host-tier slots are claimed and opened by
        // `ServedBank::begin_host_backing()` AFTER `bind_head()` releases
        // `head_upload_peak_bytes`, so `prepare_target_bank` holds no unbacked
        // host-tier backing claim.
        self.host_backing = None;
        if floor_deferred {
            ledgers
                .split_records(bank_claim, execution.load())
                .map_err(crate::ResidencyError::Invalid)?;
        } else {
            ledgers
                .split_bank_growth_records(bank_claim, execution.load())
                .map_err(crate::ResidencyError::Invalid)?;
        }
        self.ledgers = ledgers.clone();
        self.execution = execution;
        Ok(())
    }

    /// Open the streamed expert bank into `target.bank`, charging any
    /// non-pooled bank allocations against `charges` (from `bank_claim`).
    pub fn open_target_bank(
        &mut self,
        charges: &seismic::Charges,
        package: &magnitude_artifacts::Package,
        target: &mut crate::ResidentTarget,
    ) -> Result<(), crate::ResidencyError> {
        target.bank = self
            .open_expert_bank(charges, package.target(), package.draft())
            .map_err(crate::ResidencyError::from)?;
        target.ledgers = self.ledgers.clone();
        Ok(())
    }

    pub fn load_head(
        &mut self,
        charges: &seismic::Charges,
        definition: &magnitude_family_contracts::ModelDefinition,
        package: &magnitude_artifacts::Package,
    ) -> Result<Option<crate::ResidentHead>, crate::ResidencyError> {
        self.load_head_for_owned(charges, definition, package, None)
    }

    pub fn load_head_for_owned(
        &mut self,
        charges: &seismic::Charges,
        definition: &magnitude_family_contracts::ModelDefinition,
        package: &magnitude_artifacts::Package,
        owned_experts: Option<u64>,
    ) -> Result<Option<crate::ResidentHead>, crate::ResidencyError> {
        crate::resident_weights::validate_definition_package_for_owned(
            definition,
            package,
            owned_experts,
        )?;
        if let Some(weights) = self.execution.load().head().map(|weights| weights.to_vec()) {
            // A draft head's weights are the target's; a separate draft's
            // are its own component's, beside the target's tied ones.
            self.preload_components(
                charges,
                package,
                &weights,
                crate::resident_weights::activation_dtype(definition.decoder.activation_dtype),
            )?;
        }
        crate::resident_weights::import_optional_head(definition, package, self, charges)
    }

    pub fn load_vision(
        &mut self,
        charges: &seismic::Charges,
        definition: &magnitude_family_contracts::ModelDefinition,
        package: &magnitude_artifacts::Package,
    ) -> Result<Option<crate::ResidentVision>, crate::ResidencyError> {
        self.load_vision_for_owned(charges, definition, package, None)
    }

    pub fn load_vision_for_owned(
        &mut self,
        charges: &seismic::Charges,
        definition: &magnitude_family_contracts::ModelDefinition,
        package: &magnitude_artifacts::Package,
        owned_experts: Option<u64>,
    ) -> Result<Option<crate::ResidentVision>, crate::ResidencyError> {
        crate::resident_weights::validate_definition_package_for_owned(
            definition,
            package,
            owned_experts,
        )?;
        if let (Some(weights), Some(projector)) = (
            self.execution
                .load()
                .vision()
                .map(|weights| weights.to_vec()),
            package.projector(),
        ) {
            self.preload_component(charges, projector, &weights, DType::F32)?;
        }
        crate::resident_weights::import_optional_vision(definition, package, self, charges)
    }
}

/// Extract the resident F32 byte slice of a second-level scale (`WeightScalePlan`)
/// for `slice`. A single stored value repeats `scale.extent` times; per-expert
/// scales sliced with `AxisSlice::Leading { start, len }` take `[start..start+len)`.
fn slice_scale_bytes(
    values: &[u8],
    scale: &crate::WeightScalePlan,
    slice: &crate::mesh::AxisSlice,
) -> Result<Vec<u8>, WeightImportError> {
    let extent = usize::try_from(scale.extent)
        .map_err(|_| invalid("scale extent exceeds the host address range"))?;
    let elem = size_of::<f32>();
    if scale.stored == 1 {
        return Ok(values.repeat(extent));
    }
    let start = match *slice {
        crate::mesh::AxisSlice::Leading { start, len }
            if !scale.folded_per_expert && scale.extent == len =>
        {
            usize::try_from(start)
                .map_err(|_| invalid("scale slice start exceeds the host address range"))?
        }
        _ => 0,
    };
    let byte_start = start
        .checked_mul(elem)
        .ok_or_else(|| invalid("scale slice byte start overflow"))?;
    let byte_end = start
        .checked_add(extent)
        .and_then(|end| end.checked_mul(elem))
        .ok_or_else(|| invalid("scale slice byte end overflow"))?;
    if byte_end > values.len() {
        return Err(invalid(format!(
            "second-level scale {:?} slice [{}..{}) exceeds stored extent {}",
            scale.tensor,
            start,
            start + extent,
            scale.stored
        )));
    }
    Ok(values[byte_start..byte_end].to_vec())
}

/// Fuse optional per-matrix F32 scales (`tensor_scales`: `extent` F32s, or
/// `None` for 1.0) with stored F16 per-row scales (`row_values`: `[stored_m, stored_rows]`
/// or `[stored_rows]`) into resident F32 bytes `[extent, rows]`, applying
/// `AxisSlice::Leading`, `scale.row_offset`, and `AxisSlice::Rows`/`MultiRows`.
fn fuse_row_scale_bytes(
    tensor_scales: Option<&[u8]>,
    row_values: &[u8],
    scale: &crate::WeightScalePlan,
    slice: &crate::mesh::AxisSlice,
) -> Result<Vec<u8>, WeightImportError> {
    let extent = usize::try_from(scale.extent)
        .map_err(|_| invalid("row scale extent exceeds the host address range"))?;
    let rows = usize::try_from(scale.rows)
        .map_err(|_| invalid("row scale rows exceeds the host address range"))?;
    let stored_rows = usize::try_from(scale.stored_rows)
        .map_err(|_| invalid("row scale stored_rows exceeds the host address range"))?;
    let row_offset = usize::try_from(scale.row_offset)
        .map_err(|_| invalid("row scale row_offset exceeds the host address range"))?;
    let matrix_start = match *slice {
        crate::mesh::AxisSlice::Leading { start, len }
            if !scale.folded_per_expert && scale.extent == len =>
        {
            usize::try_from(start)
                .map_err(|_| invalid("row scale matrix start exceeds the host address range"))?
        }
        _ => 0,
    };
    let row_ranges: Vec<(usize, usize)> = match slice {
        crate::mesh::AxisSlice::Rows { start, len } => {
            let s = usize::try_from(*start)
                .map_err(|_| invalid("row scale slice start overflow"))?;
            let l = usize::try_from(*len)
                .map_err(|_| invalid("row scale slice len overflow"))?;
            let r_start = row_offset
                .checked_add(s)
                .ok_or_else(|| invalid("row scale slice start overflow"))?;
            vec![(r_start, l)]
        }
        crate::mesh::AxisSlice::MultiRows(ranges) => ranges
            .iter()
            .map(|&(start, len)| {
                let s = usize::try_from(start)
                    .map_err(|_| invalid("row scale multi-row start overflow"))?;
                let l = usize::try_from(len)
                    .map_err(|_| invalid("row scale multi-row len overflow"))?;
                let r_start = row_offset
                    .checked_add(s)
                    .ok_or_else(|| invalid("row scale multi-row offset overflow"))?;
                Ok((r_start, l))
            })
            .collect::<Result<Vec<_>, WeightImportError>>()?,
        _ => vec![(row_offset, rows)],
    };
    let perm_order: Vec<usize> = scale
        .row_permutation
        .iter()
        .map(|&idx| {
            usize::try_from(idx)
                .map_err(|_| invalid("row scale permutation index exceeds host address range"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let perm_period = perm_order.len();
    let mut out = Vec::with_capacity(
        extent
            .checked_mul(rows)
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .ok_or_else(|| invalid("row scale output size overflow"))?,
    );
    for m in 0..extent {
        let t_scale = match tensor_scales {
            Some(bytes) => {
                let off = m * size_of::<f32>();
                f32::from_le_bytes(bytes[off..off + 4].try_into().expect("four bytes"))
            }
            None => 1.0f32,
        };
        let src_matrix = matrix_start
            .checked_add(m)
            .ok_or_else(|| invalid("row scale matrix index overflow"))?;
        let matrix_row_base = src_matrix
            .checked_mul(stored_rows)
            .ok_or_else(|| invalid("row scale matrix base overflow"))?;
        for &(r_start, r_len) in &row_ranges {
            if perm_period == 0 {
                let elem_start = matrix_row_base
                    .checked_add(r_start)
                    .ok_or_else(|| invalid("row scale elem start overflow"))?;
                let byte_start = elem_start
                    .checked_mul(size_of::<u16>())
                    .ok_or_else(|| invalid("row scale byte start overflow"))?;
                let byte_end = elem_start
                    .checked_add(r_len)
                    .and_then(|end| end.checked_mul(size_of::<u16>()))
                    .ok_or_else(|| invalid("row scale byte end overflow"))?;
                if byte_end > row_values.len() {
                    return Err(invalid(format!(
                        "per-row scale {:?} slice exceeds stored bytes",
                        scale.row_tensor
                    )));
                }
                for pair in row_values[byte_start..byte_end].chunks_exact(2) {
                    let r = seismic::f16_to_f32(u16::from_le_bytes([pair[0], pair[1]]));
                    out.extend_from_slice(&(t_scale * r).to_le_bytes());
                }
            } else {
                for local in 0..r_len {
                    let logical_r = r_start
                        .checked_add(local)
                        .ok_or_else(|| invalid("row scale logical row overflow"))?;
                    let group = logical_r / perm_period;
                    let stored_r = group
                        .checked_mul(perm_period)
                        .and_then(|base| base.checked_add(perm_order[logical_r % perm_period]))
                        .ok_or_else(|| invalid("row scale permuted row overflow"))?;
                    if stored_r >= stored_rows {
                        return Err(invalid(format!(
                            "per-row scale {:?} permuted row {stored_r} exceeds stored rows {stored_rows}",
                            scale.row_tensor
                        )));
                    }
                    let byte_off = matrix_row_base
                        .checked_add(stored_r)
                        .and_then(|idx| idx.checked_mul(size_of::<u16>()))
                        .ok_or_else(|| invalid("row scale byte offset overflow"))?;
                    if byte_off
                        .checked_add(size_of::<u16>())
                        .is_none_or(|end| end > row_values.len())
                    {
                        return Err(invalid(format!(
                            "per-row scale {:?} permuted index exceeds stored bytes",
                            scale.row_tensor
                        )));
                    }
                    let r = seismic::f16_to_f32(u16::from_le_bytes([
                        row_values[byte_off],
                        row_values[byte_off + 1],
                    ]));
                    out.extend_from_slice(&(t_scale * r).to_le_bytes());
                }
            }
        }
    }
    Ok(out)
}

/// A weight's resident second-level scale (`WeightPlan::scale`) on `device`:
/// its stored F32 values (and/or F16 per-row values fused in F32), uploaded in
/// `scale.resident_shape()`. A banked expert stack's is its bank's.
pub(crate) fn import_scale(
    charges: &seismic::Charges,
    artifact: &GgufArtifact,
    scale: &crate::WeightScalePlan,
) -> Result<Tensor, WeightImportError> {
    import_scale_sliced(charges, artifact, scale, &crate::mesh::AxisSlice::Full)
}

pub(crate) fn import_scale_sliced(
    charges: &seismic::Charges,
    artifact: &GgufArtifact,
    scale: &crate::WeightScalePlan,
    slice: &crate::mesh::AxisSlice,
) -> Result<Tensor, WeightImportError> {
    let tensor_bytes = if let Some(ref tensor_name) = scale.tensor {
        let descriptor = WeightDescriptor::stored(tensor_name.as_str(), [scale.stored]);
        let Stored::Dense { tensor: stored, .. } = Stored::from_gguf(artifact, &descriptor)? else {
            return Err(invalid(format!(
                "second-level scale {:?} is not stored dense",
                tensor_name
            )));
        };
        if stored.dtype != DType::F32 || stored.shape != [scale.stored] {
            return Err(invalid(format!(
                "second-level scale {:?} differs from the admitted WeightPlan",
                tensor_name
            )));
        }
        let values = stored.read()?;
        Some(slice_scale_bytes(&values, scale, slice)?)
    } else {
        None
    };
    let bytes = if let Some(ref row_name) = scale.row_tensor {
        let stored_shape: Vec<u64> = if scale.stacked {
            // Leading slice may narrow `scale.extent`; recover full stored stack extent from header.
            let header = artifact
                .directory()
                .tensors
                .iter()
                .find(|t| t.name == *row_name)
                .ok_or_else(|| invalid(format!("per-row scale {row_name:?} absent from artifact")))?;
            header.shape.clone()
        } else {
            vec![scale.stored_rows]
        };
        let descriptor = WeightDescriptor::stored(row_name.as_str(), stored_shape.clone());
        let Stored::Dense { tensor: stored, .. } = Stored::from_gguf(artifact, &descriptor)? else {
            return Err(invalid(format!(
                "per-row scale {:?} is not stored dense",
                row_name
            )));
        };
        if stored.dtype != DType::F16 || stored.shape != stored_shape {
            return Err(invalid(format!(
                "per-row scale {:?} differs from the admitted WeightPlan",
                row_name
            )));
        }
        let row_values = stored.read()?;
        fuse_row_scale_bytes(tensor_bytes.as_deref(), &row_values, scale, slice)?
    } else {
        tensor_bytes.ok_or_else(|| invalid("WeightScalePlan names neither tensor nor row_tensor"))?
    };
    let shape = scale.resident_shape();
    Tensor::from_host(charges, Element::f32(), &shape, &bytes)
        .map_err(|error| WeightImportError::allocating(seismic::Contract::DeviceOnly, &error))
}

/// Read a layer's per-expert output RMSNorm weights (`[E, H]`) from `artifact`
/// as host F32 for the CPU site.
fn read_expert_output_norm(
    artifact: &GgufArtifact,
    weight: &crate::WeightPlan,
) -> Result<Arc<[f32]>, WeightImportError> {
    let Stored::Dense { tensor: stored, .. } = Stored::from_gguf(artifact, &weight.descriptor)? else {
        return Err(invalid(format!(
            "expert output norm {:?} is not stored dense",
            weight.descriptor.name
        )));
    };
    let bytes = stored.read()?;
    let f32_bytes = match stored.dtype {
        DType::F32 => bytes,
        dtype => {
            let out_len = crate::planning::elements(&stored.shape)
                .and_then(|count| usize::try_from(count).ok())
                .and_then(|count| count.checked_mul(4))
                .ok_or_else(|| {
                    invalid(format!(
                        "expert output norm {:?} byte length overflows",
                        weight.descriptor.name
                    ))
                })?;
            let mut out = TransientBuffer::zeroed(out_len).map_err(|error| {
                invalid(format!(
                    "expert output norm {:?} decode buffer: {error}",
                    weight.descriptor.name
                ))
            })?;
            Element::dense(dtype)
                .decode_f32_bytes_into_host(&stored.shape, &bytes, &mut out)
                .ok_or_else(|| {
                    invalid(format!(
                        "expert output norm {:?} has unsupported dtype {dtype:?}",
                        weight.descriptor.name
                    ))
                })?;
            out
        }
    };
    if f32_bytes.len() % 4 != 0 {
        return Err(invalid(format!(
            "expert output norm {:?} has {} bytes, no whole f32s",
            weight.descriptor.name,
            f32_bytes.len()
        )));
    }
    Ok(f32_bytes
        .chunks_exact(4)
        .map(|word| f32::from_le_bytes(word.try_into().expect("four bytes")))
        .collect())
}

/// Attribution only. Timed encoders add overhead, and one import entry has
/// one launch today. Keep a mismatch diagnostic rather than affecting load.
fn report_timed_import(
    batch: usize,
    weights: &[(String, String, u64)],
    submissions: &[TracedSubmission],
) {
    let launches = submissions
        .iter()
        .flat_map(|submission| &submission.launches)
        .collect::<Vec<_>>();
    if launches.len() != weights.len() {
        eprintln!(
            "magnitude-engine: timed import batch {batch}: {} launches for {} weights",
            launches.len(),
            weights.len()
        );
        return;
    }
    let mut by_format = BTreeMap::<String, (usize, u64, f64)>::new();
    let mut slowest = Vec::new();
    for (launch, (name, format, bytes)) in launches.into_iter().zip(weights) {
        let seconds = launch.device.map_or(0.0, |(start, end)| end - start);
        let entry = by_format.entry(format.clone()).or_default();
        entry.0 += 1;
        entry.1 += bytes;
        entry.2 += seconds;
        slowest.push((seconds, name, format, bytes));
    }
    eprintln!("magnitude-engine: timed import batch {batch} (measurement encoders)");
    for (format, (count, bytes, seconds)) in by_format {
        eprintln!(
            "magnitude-engine: import format={format} weights={count} source_bytes={bytes} device_ms={:.3}",
            seconds * 1000.0
        );
    }
    slowest.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (seconds, name, format, bytes) in slowest.into_iter().take(10) {
        eprintln!(
            "magnitude-engine: import slow_weight={name} format={format} source_bytes={bytes} device_ms={:.3}",
            seconds * 1000.0
        );
    }
}

type ComponentImport<T> = fn(
    &mut ResidencyStore,
    &seismic::Charges,
    &magnitude_family_contracts::ModelDefinition,
    &magnitude_artifacts::Package,
    Option<u64>,
) -> Result<Option<T>, crate::ResidencyError>;

/// A one-shot optional component authority. Numerical stages receive this
/// typed loader, never direct mutable access to the weight cache. Success or
/// failure is retained so concurrent request paths cannot trigger a second
/// import after the first attempt.
pub struct ComponentLoader<T: Clone> {
    store: RefCell<ResidencyStore>,
    definition: Rc<magnitude_family_contracts::ModelDefinition>,
    package: std::sync::Arc<magnitude_artifacts::Package>,
    import: ComponentImport<T>,
    owned_experts: Option<u64>,
    cached: RefCell<Option<Result<T, Rc<crate::ResidencyError>>>>,
    /// The claims of the imports the component brought into its cache,
    /// released as they are ([`Self::unload`]).
    claims: RefCell<Vec<crate::memory::ledger::Claim>>,
}

impl<T: Clone> ComponentLoader<T> {
    /// The bytes of the imports the component brought into its cache, as
    /// imported: none of another component's it found there.
    pub fn own_bytes(&self) -> Result<u64, &'static str> {
        let store = self.store.borrow();
        store.resident.bytes(store.importer)
    }

    /// The ledger `Changes` coordinator of this component's residency store.
    pub(crate) fn changes(&self) -> std::sync::Arc<crate::memory::ledger::Changes> {
        self.store.borrow().changes().clone()
    }

    /// The device ledgers of this component's residency store.
    pub(crate) fn ledgers(&self) -> crate::memory::ledger::DeviceLedgers {
        self.store.borrow().ledgers.clone()
    }

    /// The opened device of this component's residency store.
    pub(crate) fn device(&self) -> Device {
        (*self.store.borrow().device).clone()
    }

    /// The execution plan of this component's residency store.
    pub(crate) fn execution_plan(&self) -> ExecutionPlan {
        self.store.borrow().execution.clone()
    }

    /// Sharded growing state pools opened on this component's residency store,
    /// when loaded via [`crate::experts::LoadPools::open_sharded_at`].
    pub(crate) fn sharded_state_pools(&self) -> Option<magnitude_state::StatePools> {
        self.store.borrow().sharded_state_pools()
    }

    /// Drop the imports the component brought into its cache; another
    /// component's it found there stay resident with their storage identity.
    pub fn unload(&self) {
        if matches!(&*self.cached.borrow(), Some(Ok(_))) {
            *self.cached.borrow_mut() = None;
        }
        let store = self.store.borrow();
        // The import's free and its claims' release are one change.
        store.changes().clone().change(|_| {
            store.resident.release(store.importer);
            self.claims.borrow_mut().clear();
        });
    }

    /// Snapshot the component's own `ResidentTable::Whole` weights into host
    /// RAM and release their device allocations and device claims atomically.
    /// Returns `Ok(None)` if the component is not imported or contains
    /// non-parkable (streamed/stored) weights.
    pub(crate) fn park_to_host(
        &self,
        host_claim: Option<crate::memory::ledger::Claim>,
    ) -> Result<Option<ParkedComponent>, crate::ResidencyError> {
        if !self.imported() {
            return Ok(None);
        }
        let Some((weights, total_bytes)) = ({
            let store = self.store.borrow();
            store.resident.snapshot_whole_to_host(store.importer)?
        }) else {
            return Ok(None);
        };
        *self.cached.borrow_mut() = None;
        let store = self.store.borrow();
        store.changes().clone().change(|_| {
            store.resident.release(store.importer);
            self.claims.borrow_mut().clear();
        });
        Ok(Some(ParkedComponent {
            weights,
            total_bytes,
            _host_claim: host_claim,
        }))
    }

    /// Restore a previously parked component directly from host RAM via H2D
    /// into `held` device claims, repopulating the residency cache so `load`
    /// hits 100% cache with zero disk reads or CPU repacking. On error, any
    /// partially uploaded tensors are released so no device bytes leak.
    pub(crate) fn restore_from_parked(
        &self,
        mut held: crate::memory::ledger::Held,
        parked: ParkedComponent,
    ) -> Result<T, (Rc<crate::ResidencyError>, ParkedComponent)> {
        assert!(
            !self.imported(),
            "invariant violated: restoring a parked component that is already imported"
        );
        let device = self.store.borrow().device().clone();
        let importer = self.store.borrow().importer;
        let restored = held.allocate(&device, |charges| {
            for (key, pw) in &parked.weights {
                let tensor = pw.tensor.restore_to_device(charges).map_err(Rc::new)?;
                let scale = pw
                    .scale
                    .as_ref()
                    .map(|s| s.restore_to_device(charges))
                    .transpose()
                    .map_err(Rc::new)?;
                let bound = pw
                    .bound
                    .as_ref()
                    .map(|b| b.restore_to_device(charges))
                    .transpose()
                    .map_err(Rc::new)?;
                let weight = ResidentWeight {
                    descriptor: pw.descriptor.clone(),
                    tensor,
                    scale,
                    bound,
                    table: ResidentTable::whole(),
                };
                self.store.borrow().resident.insert(key.clone(), weight, importer);
            }
            self.load(charges)
        });
        match restored {
            Ok(component) => {
                let mut claims = held.into_claims();
                claims
                    .iter_mut()
                    .for_each(crate::memory::ledger::Claim::fit_allocated);
                *self.claims.borrow_mut() = claims;
                drop(parked);
                Ok(component)
            }
            Err(error) => {
                *self.cached.borrow_mut() = None;
                let store = self.store.borrow();
                store.changes().clone().change(|_| {
                    store.resident.release(importer);
                });
                Err((error, parked))
            }
        }
    }

    fn new(
        mut store: ResidencyStore,
        definition: Rc<magnitude_family_contracts::ModelDefinition>,
        package: std::sync::Arc<magnitude_artifacts::Package>,
        import: ComponentImport<T>,
        importer: Importer,
        owned_experts: Option<u64>,
    ) -> Self {
        store.importer = importer;
        Self {
            store: RefCell::new(store),
            definition,
            package,
            import,
            owned_experts,
            cached: RefCell::new(None),
            claims: RefCell::new(Vec::new()),
        }
    }

    /// The claims of its imports, taken while the component idles as cache
    /// (`ExecutorDomain::release_yielded`): none are left with it.
    pub(crate) fn take_claims(&self) -> Vec<crate::memory::ledger::Claim> {
        std::mem::take(&mut *self.claims.borrow_mut())
    }

    /// The claims of its imports, committed again as it is used
    /// (`ExecutorDomain::activate_components`).
    ///
    /// # Panics
    /// Where it holds claims already.
    pub(crate) fn restore_claims(&self, claims: Vec<crate::memory::ledger::Claim>) {
        let mut held = self.claims.borrow_mut();
        assert!(held.is_empty(), "invariant violated: a component's claims restored beside others");
        *held = claims;
    }

    /// Whether the component is imported ([`Self::import`]).
    pub fn imported(&self) -> bool {
        matches!(&*self.cached.borrow(), Some(Ok(_)))
    }

    /// The component, where it is imported ([`Self::import`]).
    pub fn resident(&self) -> Option<T> {
        match &*self.cached.borrow() {
            Some(Ok(component)) => Some(component.clone()),
            _ => None,
        }
    }

    /// Import one of the component's weights ahead of [`Self::import`], which
    /// then finds it in the cache: under `held`, the claims of its storage,
    /// kept until [`Self::unload`], and `upload`, its transient upload window,
    /// released before this returns. A caller that gives up before the
    /// component is imported drops what it brought in with [`Self::unload`].
    pub(crate) fn preload(
        &self,
        mut held: crate::memory::ledger::Held,
        upload: crate::memory::ledger::Held,
        weight: &WeightPlan,
    ) -> Result<(), crate::ResidencyError> {
        assert!(!self.imported(), "invariant violated: a weight preloaded for an imported component");
        let device = self.store.borrow().device().clone();
        held.allocate(&device, |charges| {
            self.store.borrow_mut().preload_weight(
                charges,
                upload,
                &self.definition,
                &self.package,
                weight,
            )
        })?;
        self.claims.borrow_mut().extend(held.into_claims());
        Ok(())
    }

    /// Import the component under `held`, the claims of the bytes its
    /// import brings into its cache beside those [`Self::preload`] did, kept
    /// until [`Self::unload`], and
    /// `upload`, the transient upload window for import workspaces, released
    /// as soon as the import ends. An attempt made before is returned as it
    /// ended, `held` and `upload` released.
    pub fn import(
        &self,
        mut held: crate::memory::ledger::Held,
        upload: crate::memory::ledger::Held,
    ) -> Result<T, Rc<crate::ResidencyError>> {
        assert!(!self.imported(), "invariant violated: a component is imported once until unloaded");
        // The import's allocations charge its claims as Seismic makes them,
        // one change with the import; transient workspaces charge `upload`.
        let device = self.store.borrow().device().clone();
        self.store.borrow_mut().with_upload(upload);
        let imported = held.allocate(&device, |charges| self.load(charges));
        self.store.borrow_mut().release_upload();
        if imported.is_ok() {
            self.claims.borrow_mut().extend(held.into_claims());
        }
        imported
    }

    pub fn load(&self, charges: &seismic::Charges) -> Result<T, Rc<crate::ResidencyError>> {
        if let Some(cached) = self.cached.borrow().as_ref() {
            return cached.clone();
        }
        let imported = (self.import)(
            &mut self.store.borrow_mut(),
            charges,
            &self.definition,
            &self.package,
            self.owned_experts,
        )
        .and_then(|component| {
            component.ok_or_else(|| {
                crate::ResidencyError::Invalid(
                    "enabled component is absent from the package".into(),
                )
            })
        })
        .map_err(Rc::new);
        match &imported {
            Ok(_) => {
                *self.cached.borrow_mut() = Some(imported.clone());
            }
            Err(err) => {
                // Release any tensors already imported by this failed attempt so
                // a partial load never leaks device VRAM across retries, and
                // never poison `self.cached` on transient allocation, capacity,
                // or submit refusals so a retry after VRAM reclaim can succeed.
                let store = self.store.borrow();
                store.changes().clone().change(|_| {
                    store.resident.release(store.importer);
                });
                let transient = matches!(
                    err.as_ref(),
                    crate::ResidencyError::Import(
                        WeightImportError::Refused { .. }
                            | WeightImportError::Allocation(_)
                            | WeightImportError::Submit(_)
                    )
                );
                if !transient {
                    *self.cached.borrow_mut() = Some(imported.clone());
                }
            }
        }
        imported
    }
}

impl ComponentLoader<crate::ResidentHead> {
    pub fn binding_constant_allocations(&self) -> Result<Vec<u64>, String> {
        self.store
            .borrow()
            .programs
            .drafter_graphs()
            .ok_or("head graph family was not prepared")?
            .binding_constant_allocations()
    }

    pub fn binding_constant_bytes(&self) -> Result<u64, String> {
        self.store
            .borrow()
            .programs
            .drafter_graphs()
            .ok_or("head graph family was not prepared")?
            .binding_constant_bytes()
    }

    pub fn head(
        store: ResidencyStore,
        definition: Rc<magnitude_family_contracts::ModelDefinition>,
        package: std::sync::Arc<magnitude_artifacts::Package>,
    ) -> Result<Self, WeightImportError> {
        Self::head_for_owned(store, definition, package, None)
    }

    pub fn head_for_owned(
        store: ResidencyStore,
        definition: Rc<magnitude_family_contracts::ModelDefinition>,
        package: std::sync::Arc<magnitude_artifacts::Package>,
        owned_experts: Option<u64>,
    ) -> Result<Self, WeightImportError> {
        if definition.head.is_none() && definition.draft.is_none() {
            return Err(invalid("the model definition enables no drafter"));
        }
        Ok(Self::new(
            store,
            definition,
            package,
            ResidencyStore::load_head_for_owned,
            Importer::Head,
            owned_experts,
        ))
    }
}

impl ComponentLoader<crate::ResidentVision> {
    pub fn binding_constant_allocations(&self) -> Result<Vec<u64>, String> {
        self.store
            .borrow()
            .programs
            .vision_graphs()
            .ok_or("vision graph family was not prepared")?
            .binding_constant_allocations()
    }

    pub fn binding_constant_bytes(&self) -> Result<u64, String> {
        self.store
            .borrow()
            .programs
            .vision_graphs()
            .ok_or("vision graph family was not prepared")?
            .binding_constant_bytes()
    }

    pub fn vision(
        store: ResidencyStore,
        definition: Rc<magnitude_family_contracts::ModelDefinition>,
        package: std::sync::Arc<magnitude_artifacts::Package>,
    ) -> Result<Self, WeightImportError> {
        Self::vision_for_owned(store, definition, package, None)
    }

    pub fn vision_for_owned(
        store: ResidencyStore,
        definition: Rc<magnitude_family_contracts::ModelDefinition>,
        package: std::sync::Arc<magnitude_artifacts::Package>,
        owned_experts: Option<u64>,
    ) -> Result<Self, WeightImportError> {
        if definition.vision.is_none() {
            return Err(invalid(
                "vision component is not enabled by the model definition",
            ));
        }
        Ok(Self::new(
            store,
            definition,
            package,
            ResidencyStore::load_vision_for_owned,
            Importer::Vision,
            owned_experts,
        ))
    }
}

fn validate_request(
    descriptor: &WeightDescriptor,
    stored: &Stored,
    target: DType,
) -> Result<usize, WeightImportError> {
    if !matches!(target, DType::F32 | DType::F16 | DType::BF16) {
        return Err(invalid("weight target must be F32, F16, or BF16"));
    }
    if descriptor
        .transformed_shape(stored.shape())
        .map_err(|error| invalid(error.to_string()))?
        != descriptor.shape
    {
        return Err(invalid(
            "stored weight does not transform to its logical descriptor",
        ));
    }
    // The stored tensor's own byte layout, before any transform.
    let count = element_count(stored.shape())?;
    match stored {
        Stored::Dense { tensor: stored, .. } => {
            if validate_dense(stored)? != count {
                return Err(invalid(
                    "stored dense weight does not match its logical descriptor",
                ));
            }
            if !matches!(stored.dtype, DType::F32 | DType::F16 | DType::BF16) {
                return Err(invalid("stored dense weight must be F32, F16, or BF16"));
            }
        }
        Stored::GgmlBlocks {
            nbytes,
            shape,
            encoding,
            ..
        } => {
            if shape
                .last()
                .is_none_or(|extent| !extent.is_multiple_of(encoding.block_elements()))
            {
                return Err(invalid("invalid packed weight block geometry"));
            }
            let blocks = u64::try_from(count)
                .ok()
                .and_then(|count| count.checked_div(encoding.block_elements()))
                .ok_or_else(|| invalid("packed weight block count overflow"))?;
            let expected = blocks
                .checked_mul(encoding.block_bytes())
                .ok_or_else(|| invalid("packed weight byte count overflow"))?;
            if *nbytes != expected {
                return Err(invalid("packed weight byte count mismatch"));
            }
            if stored.source_element().is_none() {
                return Err(invalid(format!(
                    "GGUF encoding {encoding:?} has no qualified native import"
                )));
            }
        }
    }
    Ok(count)
}

fn element_count(shape: &[u64]) -> Result<usize, WeightImportError> {
    if shape.is_empty() {
        return Err(invalid("weight shape must not be empty"));
    }
    shape.iter().try_fold(1usize, |count, extent| {
        if *extent == 0 {
            return Err(invalid("weight dimensions must be positive"));
        }
        count
            .checked_mul(
                usize::try_from(*extent)
                    .map_err(|_| invalid("weight dimension exceeds host address range"))?,
            )
            .ok_or_else(|| invalid("weight element count overflow"))
    })
}

fn validate_dense(stored: &StoredTensor) -> Result<usize, WeightImportError> {
    let count = element_count(&stored.shape)?;
    let bytes = count
        .checked_mul(stored.dtype.bytes() as usize)
        .ok_or_else(|| invalid("stored dense byte count overflow"))?;
    if u64::try_from(bytes).ok() != Some(stored.nbytes) {
        return Err(invalid("stored dense byte count mismatch"));
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An expert stack's first experts are a prefix of its bytes and of its
    /// scale grid's: `leading` reads them alone, and refuses what does not
    /// divide into its leading rows.
    #[test]
    fn a_stacks_leading_experts_are_a_prefix_of_its_bytes_and_its_grid() {
        let path = std::env::temp_dir().join(format!("magnitude-leading-stack-{}.bin", std::process::id()));
        // 8 experts of 6 bytes after 16 bytes of header, then 8 of 2 bytes.
        let bytes = [vec![0xee; 16], (0..48).collect::<Vec<u8>>(), (100..116).collect::<Vec<u8>>()].concat();
        std::fs::write(&path, &bytes).unwrap();
        let source = Arc::new(FileSource::open(&path).unwrap());
        let stack = Stored::GgmlBlocks {
            source: source.clone(),
            offset: 16,
            nbytes: 48,
            shape: vec![8, 3, 2],
            encoding: Encoding::Q4K,
            grid: Some(StoredGrid { source, offset: 64, nbytes: 16, grid: Grid::REGISTERED[0] }),
            parts: Vec::new(),
        };
        let Ok(Stored::GgmlBlocks { offset, nbytes, shape, grid: Some(grid), .. }) = stack.leading(3) else {
            panic!("a stack of 8 experts has a leading 3");
        };
        assert_eq!((offset, nbytes, shape), (16, 18, vec![3, 3, 2]));
        assert_eq!((grid.offset, grid.nbytes), (64, 6));
        assert_eq!(
            stack.leading(9).unwrap_err(),
            "its bytes hold no first 9 of its 8 leading rows in proportion",
            "more experts than the stack holds"
        );
        assert!(stack.leading(8).is_ok());
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn slice_experts_slices_primary_grid_and_appended_parts() {
        let path = std::env::temp_dir().join(format!("magnitude-slice-experts-{}.bin", std::process::id()));
        std::fs::write(&path, vec![0u8; 256]).unwrap();
        let source = Arc::new(FileSource::open(&path).unwrap());
        let stack = Stored::GgmlBlocks {
            source: source.clone(),
            offset: 16,
            nbytes: 48, // 8 experts * 6 bytes
            shape: vec![8, 3, 2],
            encoding: Encoding::Q4K,
            grid: Some(StoredGrid { source: source.clone(), offset: 64, nbytes: 16, grid: Grid::REGISTERED[0] }),
            parts: vec![StoredPart {
                source: source.clone(),
                offset: 100,
                nbytes: 32, // 8 experts * 4 bytes
                grid: Some(StoredGrid { source, offset: 140, nbytes: 24, grid: Grid::REGISTERED[0] }),
            }],
        };
        let Some(Stored::GgmlBlocks { offset, nbytes, shape, grid: Some(grid), parts, .. }) =
            stack.slice_experts(2, 3)
        else {
            panic!("expected sliced GgmlBlocks");
        };
        assert_eq!((offset, nbytes, shape), (16 + 12, 18, vec![3, 3, 2]));
        assert_eq!((grid.offset, grid.nbytes), (64 + 4, 6));
        assert_eq!(parts.len(), 1);
        assert_eq!((parts[0].offset, parts[0].nbytes), (100 + 8, 12));
        let pgrid = parts[0].grid.as_ref().expect("part grid preserved");
        assert_eq!((pgrid.offset, pgrid.nbytes), (140 + 6, 9));
        assert!(stack.slice_experts(6, 3).is_none());
        assert!(stack.slice_experts(0, 0).is_none());
        std::fs::remove_file(&path).unwrap();
    }

    /// A weight that appends stored parts has no leading rows: its parts'
    /// rows follow its own, so no prefix of its own bytes holds them, and
    /// `leading` refuses it by that cause.
    #[test]
    fn a_weight_appending_stored_parts_has_no_leading_rows() {
        let path = std::env::temp_dir().join(format!("magnitude-leading-parts-{}.bin", std::process::id()));
        std::fs::write(&path, (0..64).collect::<Vec<u8>>()).unwrap();
        let source = Arc::new(FileSource::open(&path).unwrap());
        let weight = Stored::GgmlBlocks {
            source: source.clone(),
            offset: 0,
            nbytes: 48,
            shape: vec![8, 3, 2],
            encoding: Encoding::Q4K,
            grid: None,
            parts: vec![StoredPart { source, offset: 48, nbytes: 16, grid: None }],
        };
        assert_eq!(
            weight.leading(4).unwrap_err(),
            "it appends stored parts, whose rows no prefix of its own bytes holds"
        );
        std::fs::remove_file(&path).unwrap();
    }

    /// A fused expert stack (such as `ffn_gate_up_exps.weight`, whose
    /// `ImportTransform::Rows` slices each expert's inner row axis) passes
    /// leading-slice validation against its transformed leading shape rather
    /// than its raw stored shape.
    #[test]
    fn leading_for_plan_checks_transformed_shape_for_fused_stacks() {
        use magnitude_family_contracts::{ImportTransform, RowRange};

        let path = std::env::temp_dir().join(format!("magnitude-leading-fused-{}.bin", std::process::id()));
        std::fs::write(&path, vec![0u8; 384 * 64]).unwrap();
        let source = Arc::new(FileSource::open(&path).unwrap());
        let stored = Stored::GgmlBlocks {
            source,
            offset: 0,
            nbytes: 384 * 64,
            shape: vec![384, 4608, 4608],
            encoding: Encoding::Q4K,
            grid: None,
            parts: Vec::new(),
        };
        let descriptor = WeightDescriptor {
            name: "blk.0.ffn_gate_up_exps.weight".into(),
            shape: vec![384, 2304, 4608],
            transforms: vec![ImportTransform::Rows(RowRange { start: 0, rows: 2304 })],
        };
        let plan = crate::WeightPlan {
            role: magnitude_family_contracts::WeightRole {
                scope: magnitude_family_contracts::WeightScope::Target,
                kind: magnitude_family_contracts::WeightKind::ExpertGate,
            },
            component: crate::planning::ArtifactComponent {
                kind: crate::planning::ArtifactComponentKind::Target,
                identity: magnitude_artifacts::ArtifactIdentity([0; 32]),
            },
            descriptor,
            source: Element::named("gguf_q4_k").unwrap(),
            upload: Element::named("gguf_q4_k").unwrap(),
            resident: Element::named("gguf_q4_k").unwrap(),
            shape: vec![8, 2304, 4608],
            source_bytes: 8 * 64,
            resident_bytes: 8 * 32,
            scale: None,
            bound: 0,
            holding: crate::Holding::Whole,
            slice: crate::mesh::AxisSlice::Full,
        };
        let sliced = stored
            .clone()
            .leading_for_plan(&plan)
            .expect("transformed leading shape matches fused gate_up plan");
        assert_eq!(sliced.shape(), &[8, 4608, 4608]);

        let mismatched = crate::WeightPlan {
            shape: vec![8, 1024, 4608],
            ..plan
        };
        assert!(
            stored.leading_for_plan(&mismatched).is_err(),
            "mismatched transformed shape must still be rejected"
        );
        std::fs::remove_file(&path).unwrap();
    }

    /// A banked stored table the bank shrinks after its import is read at
    /// what its slots are charged then: the importer's bytes fall with the
    /// slots' charge, never above it.
    #[test]
    fn an_imported_table_is_counted_at_its_resized_charge() {
        const ROWS: u64 = 4096;
        let path = std::env::temp_dir().join(format!("magnitude-imported-table-{}.bin", std::process::id()));
        std::fs::write(&path, vec![0u8; 100 + ROWS as usize * 90]).unwrap();
        let device = crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), seismic::BackendName::Cpu).unwrap();
        let descriptor = WeightDescriptor::stored("ngram", [ROWS, 160]);
        // A granule a record of 256 slots, as the bank's pool sizes one.
        let regions = [seismic::SlabRegion { element: Element::named("iq4g32s@rows16").unwrap(), row_shape: vec![256, 160] }];
        let slab = seismic::SlabLayout::for_regions(1, 1, &regions).unwrap();
        let granule = slab.slab_bytes.next_multiple_of(slab.slab_alignment);
        let entry: Arc<dyn seismic::memory::Entry> = Arc::new(seismic::memory::Tally::unbounded(seismic::StoreIdentity::HostRam));
        let pool = seismic::Pool::open(&seismic::PoolCharges::one(&device.charges_in(seismic::Contract::Shared, entry)), seismic::Contract::Shared, granule, 2 * granule).unwrap();
        let table = Arc::new(
            StoredTable::new(
                &seismic::Charges::tally(&device),
                &descriptor,
                Element::named("gguf_iq4_nl").unwrap(),
                Element::named("iq4g32s@rows16").unwrap(),
                ROWS,
                160,
                crate::stored_table::StoredSlots::Banked { pool, records: 4, record_rows: 256 },
                crate::planning::DirectoryForm::Hashed,
                vec![crate::stored_table::RowRange {
                    source: seismic_io::Reader::open(&path, seismic_io::CachePolicy::Uncached).unwrap(),
                    first: 100,
                    bytes: 90,
                }],
                None,
            )
            .unwrap(),
        );
        let key = ResidencyKey {
            artifact: magnitude_artifacts::ArtifactIdentity([0; 32]),
            descriptor: descriptor.clone(),
            source: Element::named("iq4g32s@rows16").unwrap(),
            upload: Element::named("iq4g32s@rows16").unwrap(),
            resident: Element::named("iq4g32s@rows16").unwrap(),
            shape: vec![4, 1, 32],
            scale: None,
            bound: 0,
            holding: crate::Holding::Streamed(crate::planning::StreamedRows {
                table_rows: 100,
                staging_rows: 0,
                landing_rows: 0,
                directory: crate::planning::DirectoryForm::Hashed,
                fill: crate::planning::TableFill::Stored,
            }),
            slice: crate::mesh::AxisSlice::Full,
            banked: true,
        };
        let weight = ResidentWeight::stored(descriptor, table.clone());
        let imports = Imports::default();
        let imported = imports.insert(key, weight.clone(), Importer::Target);
        table.resize(2).unwrap().unwrap();
        assert!(weight.storage_bytes() < imported);
        assert_eq!(imports.bytes(Importer::Target), Ok(weight.storage_bytes()));
        drop((imports, weight, table));
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn checked_element_count_rejects_invalid_shapes() {
        assert_eq!(element_count(&[2, 3, 4]).unwrap(), 24);
        assert!(element_count(&[]).is_err());
        assert!(element_count(&[2, 0]).is_err());
        assert!(element_count(&[u64::MAX, 2]).is_err());
    }

    #[test]
    fn residency_keys_separate_artifact_components() {
        let base_descriptor = WeightDescriptor {
            name: "shared.weight".into(),
            shape: vec![4, 32],
            transforms: Vec::new(),
        };
        let target = ResidencyKey {
            artifact: magnitude_artifacts::ArtifactIdentity([1; 32]),
            descriptor: base_descriptor.clone(),
            source: Element::bf16(),
            upload: Element::bf16(),
            resident: Element::bf16(),
            shape: vec![4, 32],
            scale: None,
            bound: 0,
            holding: crate::Holding::Whole,
            slice: crate::mesh::AxisSlice::Full,
            banked: false,
        };
        let projector = ResidencyKey {
            artifact: magnitude_artifacts::ArtifactIdentity([2; 32]),
            ..target.clone()
        };
        assert_ne!(target, projector);
        // Two row ranges of one stored tensor are distinct resident weights.
        let first_rows = ResidencyKey {
            descriptor: WeightDescriptor {
                transforms: vec![magnitude_family_contracts::ImportTransform::Rows(
                    magnitude_family_contracts::RowRange { start: 0, rows: 2 },
                )],
                ..base_descriptor
            },
            ..target.clone()
        };
        assert_ne!(target, first_rows);
    }

    /// `ResidencyKey::for_plan` must be at least as fine-grained as
    /// `BankTable::shares_storage_with`: any difference in descriptor shape,
    /// source/upload element, planned shape (records/record_rows/width),
    /// scale, packing bound, holding, or banked state must produce a distinct
    /// cache key so `ResidencyStore` never returns a false cache hit.
    #[test]
    fn residency_key_matches_bank_table_storage_granularity() {
        let streamed = crate::planning::StreamedRows {
            table_rows: 1024,
            staging_rows: 0,
            landing_rows: 0,
            directory: crate::planning::DirectoryForm::Hashed,
            fill: crate::planning::TableFill::Stored,
        };
        let base_plan = WeightPlan {
            role: magnitude_family_contracts::WeightRole {
                scope: magnitude_family_contracts::WeightScope::Target,
                kind: magnitude_family_contracts::WeightKind::ExpertDown,
            },
            component: crate::planning::ArtifactComponent {
                kind: crate::planning::ArtifactComponentKind::Target,
                identity: magnitude_artifacts::ArtifactIdentity([7; 32]),
            },
            source: Element::bf16(),
            upload: Element::bf16(),
            resident: Element::bf16(),
            shape: vec![4, 8, 64],
            descriptor: WeightDescriptor::stored("ngram.table", vec![1024, 64]),
            source_bytes: 1024 * 64 * 2,
            resident_bytes: 4 * 8 * 64 * 2,
            scale: None,
            bound: 0,
            holding: crate::Holding::Streamed(streamed),
            slice: crate::mesh::AxisSlice::Full,
        };
        let base_key = ResidencyKey::for_plan(&base_plan, true);

        let variants: Vec<(&str, WeightPlan, bool)> = vec![
            (
                "different descriptor shape",
                WeightPlan {
                    descriptor: WeightDescriptor::stored("ngram.table", vec![512, 64]),
                    ..base_plan.clone()
                },
                true,
            ),
            (
                "different source element",
                WeightPlan { source: Element::f16(), ..base_plan.clone() },
                true,
            ),
            (
                "different upload element",
                WeightPlan { upload: Element::f32(), ..base_plan.clone() },
                true,
            ),
            (
                "different planned shape (records/record_rows)",
                WeightPlan { shape: vec![8, 4, 64], ..base_plan.clone() },
                true,
            ),
            (
                "different scale",
                WeightPlan {
                    scale: Some(crate::planning::WeightScalePlan {
                        tensor: Some("ngram.scale".into()),
                        stored: 1,
                        row_tensor: None,
                        stored_rows: 0,
                        row_offset: 0,
                        row_permutation: Vec::new(),
                        stacked: false,
                        folded_per_expert: false,
                        extent: 1,
                        rows: 1,
                        resident_bytes: 4,
                    }),
                    ..base_plan.clone()
                },
                true,
            ),
            (
                "different packing bound",
                WeightPlan { bound: 64, ..base_plan.clone() },
                true,
            ),
            (
                "different holding (directory form)",
                WeightPlan {
                    holding: crate::Holding::Streamed(crate::planning::StreamedRows {
                        directory: crate::planning::DirectoryForm::Dense,
                        ..streamed
                    }),
                    ..base_plan.clone()
                },
                true,
            ),
            (
                "different holding (whole vs streamed)",
                WeightPlan { holding: crate::Holding::Whole, ..base_plan.clone() },
                true,
            ),
            (
                "different axis slice",
                WeightPlan {
                    slice: crate::mesh::AxisSlice::Leading { start: 0, len: 4 },
                    ..base_plan.clone()
                },
                true,
            ),
            (
                "banked vs unbanked",
                base_plan.clone(),
                false,
            ),
        ];

        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).unwrap(),
            seismic::BackendName::Cpu,
        )
        .unwrap();
        let imports = Imports::default();
        let weight = ResidentWeight {
            descriptor: base_plan.descriptor.clone(),
            tensor: Tensor::zeros(&seismic::Charges::tally(&device), Element::f32(), &[4]).unwrap(),
            scale: None,
            bound: None,
            table: ResidentTable::Whole,
        };
        imports.insert(base_key.clone(), weight, Importer::Target);
        assert!(imports.get(&base_key).is_some());

        for (label, variant_plan, variant_banked) in variants {
            let variant_key = ResidencyKey::for_plan(&variant_plan, variant_banked);
            assert_ne!(
                base_key, variant_key,
                "ResidencyKey must distinguish {label}"
            );
            assert!(
                imports.get(&variant_key).is_none(),
                "ResidencyStore cache must not false-hit on {label}"
            );
        }
    }

    /// Each importer's bytes are its own imports', as imported, never what
    /// is left of another's: a head finding the target's weights in the
    /// cache it inherits counts none of them, and releasing its imports
    /// keeps every one of the target's.
    #[test]
    fn each_importers_bytes_are_its_own_imports() {
        let device = crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), seismic::BackendName::Cpu).unwrap();
        let weight = |name: &str, elements: u64| {
            let descriptor = WeightDescriptor { name: name.into(), shape: vec![elements], transforms: Vec::new() };
            let key = ResidencyKey {
                artifact: magnitude_artifacts::ArtifactIdentity([0; 32]),
                descriptor: descriptor.clone(),
                source: Element::f32(),
                upload: Element::f32(),
                resident: Element::f32(),
                shape: vec![elements],
                scale: None,
                bound: 0,
                holding: crate::Holding::Whole,
                slice: crate::mesh::AxisSlice::Full,
                banked: false,
            };
            let weight = ResidentWeight {
                descriptor,
                tensor: Tensor::zeros(&seismic::Charges::tally(&device), Element::f32(), &[elements]).unwrap(),
                scale: None,
                bound: None,
                table: ResidentTable::Whole,
            };
            (key, weight)
        };
        let imports = Imports::default();
        let mut owned = [0u64; 2];
        for (name, elements, importer) in [("embedding", 64, Importer::Target), ("output", 32, Importer::Target), ("draft", 16, Importer::Head)] {
            let (key, weight) = weight(name, elements);
            let bytes = weight.tensor.charged_bytes();
            assert_eq!(imports.insert(key, weight, importer), bytes);
            owned[usize::from(importer == Importer::Head)] += bytes;
        }
        assert_eq!(imports.bytes(Importer::Target), Ok(owned[0]));
        assert_eq!(imports.bytes(Importer::Head), Ok(owned[1]));
        assert_eq!(imports.bytes(Importer::Vision), Ok(0));
        imports.release(Importer::Head);
        assert_eq!(imports.bytes(Importer::Head), Ok(0));
        assert_eq!(imports.bytes(Importer::Target), Ok(owned[0]));
        assert!(imports.get(&weight("embedding", 64).0).is_some(), "the target's imports stay resident");
    }

    /// An allocation its store has no room for is refused for room, in the
    /// storage it was made in, never a device failure: a CPU device whose
    /// allocation is charged to a ledger that reads its store full refuses a
    /// 1 MiB weight.
    #[test]
    fn an_allocation_without_room_is_refused_for_room() {
        use crate::memory::ledger::{CommittedKind, DeviceLedgers, Ledgers, LoadShape};
        let catalog = seismic::Devices::discover(&[]).unwrap();
        let device = crate::test_support::open_backend(&catalog, seismic::BackendName::Cpu).unwrap();
        let full = crate::memory::supply::Reading::device(1 << 30, 0, crate::domain::fixtures::NO_LAG);
        let (ledgers, _) = DeviceLedgers::open_in(&Ledgers::new(), &device, std::sync::Arc::new(LoadShape { stores: Vec::new() })).read_scripted(full);
        // A load's holding of none, which grows as it allocates, in every
        // store the device reaches.
        let error = ledgers
            .holding(CommittedKind::Load, Vec::new())
            .allocate(&device, |charges| Tensor::zeros(charges, Element::bool(), &[1 << 20]))
            .expect_err("a store with no room refuses");
        assert!(
            matches!(
                WeightImportError::allocating(seismic::Contract::DeviceOnly, &error),
                WeightImportError::Refused { contract: seismic::Contract::DeviceOnly, required, .. } if required >= 1 << 20
            ),
            "{error}"
        );
    }

    #[test]
    fn leading_axis_slice_narrows_per_expert_scale_and_reads_offset_range() {
        use crate::mesh::AxisSlice;
        use crate::planning::{ArtifactComponent, ArtifactComponentKind, Holding, WeightScalePlan};
        use magnitude_family_contracts::{SublayerIndex, WeightKind, WeightRole, WeightScope};

        let full_shape = vec![4u64, 64, 128];
        let full_bytes = 4 * 64 * 128 * 2;
        let full_plan = WeightPlan {
            role: WeightRole {
                scope: WeightScope::TargetSublayer(SublayerIndex { block: 0, sublayer: 1 }),
                kind: WeightKind::ExpertUp,
            },
            component: ArtifactComponent {
                kind: ArtifactComponentKind::Target,
                identity: magnitude_family_contracts::ArtifactIdentity([0; 32]),
            },
            source: Element::f16(),
            upload: Element::f16(),
            resident: Element::f16(),
            shape: full_shape.clone(),
            descriptor: WeightDescriptor::stored("blk.0.ffn_up_exps.weight", full_shape),
            source_bytes: full_bytes,
            resident_bytes: full_bytes,
            scale: Some(WeightScalePlan {
                tensor: Some("blk.0.ffn_up_exps.scale".into()),
                stored: 4,
                row_tensor: None,
                stored_rows: 0,
                row_offset: 0,
                row_permutation: Vec::new(),
                stacked: true,
                folded_per_expert: false,
                extent: 4,
                rows: 1,
                resident_bytes: 4 * size_of::<f32>() as u64,
            }),
            bound: 0,
            holding: Holding::Whole,
            slice: AxisSlice::Full,
        };

        let slice = AxisSlice::Leading { start: 2, len: 2 };
        let sliced = full_plan
            .sliced(slice.clone(), magnitude_artifacts::gguf::Encoding::F16, None)
            .expect("Leading slice on per-expert weight");
        let sliced_scale = sliced.scale.as_ref().expect("scale preserved");
        assert_eq!(sliced_scale.stored, 4);
        assert_eq!(sliced_scale.extent, 2);
        assert_eq!(sliced_scale.resident_bytes, 2 * size_of::<f32>() as u64);

        // Verify `slice_scale_bytes` reads elements [2..4), not [0..2).
        let stored_f32s: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
        let raw_bytes: Vec<u8> = stored_f32s.iter().flat_map(|v| v.to_le_bytes()).collect();
        let sliced_bytes =
            slice_scale_bytes(&raw_bytes, sliced_scale, &sliced.slice).expect("slice_scale_bytes");
        let decoded: Vec<f32> = sliced_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(decoded, vec![3.0, 4.0]);

        // Folded scalar `WeightKind::ExpertDown` scale (`folded_per_expert = true`)
        // is folded at router selection before E-split route filtering, so
        // `Leading` slice preserves full `[global_E]` scale extent and reads `[0..global_E)`.
        let mut down_plan = full_plan.clone();
        down_plan.role.kind = WeightKind::ExpertDown;
        down_plan.scale.as_mut().unwrap().folded_per_expert = true;
        let sliced_down = down_plan
            .sliced(slice.clone(), magnitude_artifacts::gguf::Encoding::F16, None)
            .expect("Leading slice on folded scalar ExpertDown");
        let down_scale = sliced_down.scale.as_ref().expect("ExpertDown scale preserved");
        assert_eq!(down_scale.stored, 4);
        assert_eq!(down_scale.extent, 4);
        assert_eq!(down_scale.resident_bytes, 4 * size_of::<f32>() as u64);
        let down_bytes =
            slice_scale_bytes(&raw_bytes, down_scale, &sliced_down.slice).expect("ExpertDown scale bytes");
        let down_decoded: Vec<f32> = down_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(down_decoded, vec![1.0, 2.0, 3.0, 4.0]);

        // Per-row `WeightKind::ExpertDown` scale (Elastic: `row_tensor.is_some()`,
        // `folded_per_expert = false`) is applied in the `down` epilogue rather
        // than folded at router selection, so `Leading` slice narrows its extent.
        let mut row_down_plan = full_plan;
        row_down_plan.role.kind = WeightKind::ExpertDown;
        let row_scale = row_down_plan.scale.as_mut().unwrap();
        row_scale.row_tensor = Some("blk.0.ffn_down_exps.row_scale".into());
        row_scale.stored_rows = 64;
        row_scale.rows = 64;
        row_scale.folded_per_expert = false;
        row_scale.resident_bytes = 4 * 64 * size_of::<f32>() as u64;
        let sliced_row_down = row_down_plan
            .sliced(slice, magnitude_artifacts::gguf::Encoding::F16, None)
            .expect("Leading slice on per-row ExpertDown");
        let sliced_row_scale = sliced_row_down.scale.as_ref().expect("per-row ExpertDown scale preserved");
        assert_eq!(sliced_row_scale.stored, 4);
        assert_eq!(sliced_row_scale.extent, 2);
        assert_eq!(sliced_row_scale.rows, 64);
        assert_eq!(sliced_row_scale.resident_bytes, 2 * 64 * size_of::<f32>() as u64);
    }

    /// `filled_import` maps ledger capacity refusals into typed
    /// `WeightImportError::Refused { contract: Contract::Upload, .. }` (never
    /// flattening to `Invalid` or `Allocation`), and routing the same import
    /// through an active `CommittedKind::Upload` window succeeds even when the
    /// `CommittedKind::Load` claim has zero unclaimed room left.
    #[test]
    fn filled_import_uses_upload_window_and_preserves_capacity_refusal() {
        use crate::memory::ledger::{CommittedKind, DeviceLedgers, Ledgers, LoadShape};
        use crate::planning::{ArtifactComponent, ArtifactComponentKind, Holding};
        use magnitude_family_contracts::{SublayerIndex, WeightKind, WeightRole, WeightScope};

        let catalog = seismic::Devices::discover(&[]).unwrap();
        let device = crate::test_support::open_backend(&catalog, seismic::BackendName::Cpu).unwrap();

        let dir = std::env::temp_dir().join(format!(
            "magnitude-residency-upload-test-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("expert.bin");
        let elements = 256u64 * 1024; // 1 MiB f32
        let byte_len = elements * 4;
        std::fs::write(&path, vec![0u8; byte_len as usize]).unwrap();
        let file = Arc::new(FileSource::open(&path).unwrap());
        let stored = Stored::dense(StoredTensor {
            source: file,
            offset: 0,
            nbytes: byte_len,
            dtype: DType::F32,
            shape: vec![elements],
        });
        let weight = WeightPlan {
            role: WeightRole {
                scope: WeightScope::TargetSublayer(SublayerIndex { block: 0, sublayer: 1 }),
                kind: WeightKind::ExpertUp,
            },
            component: ArtifactComponent {
                kind: ArtifactComponentKind::Target,
                identity: magnitude_family_contracts::ArtifactIdentity([0; 32]),
            },
            source: Element::f32(),
            upload: Element::f32(),
            resident: Element::f32(),
            shape: vec![elements],
            descriptor: WeightDescriptor::stored("blk.0.ffn_up_exps.weight", vec![elements]),
            source_bytes: byte_len,
            resident_bytes: byte_len,
            scale: None,
            bound: 0,
            holding: Holding::Whole,
            slice: crate::mesh::AxisSlice::Full,
        };

        // Store has room ONLY for `upload_window` (1 MiB) + `weights` (1 MiB),
        // with 0 B unclaimed headroom left once both are claimed.
        let store_room = byte_len * 2;
        let reading = crate::memory::supply::Reading::device(
            store_room,
            store_room,
            crate::domain::fixtures::NO_LAG,
        );
        let (ledgers, _) = DeviceLedgers::open_in(
            &Ledgers::new(),
            &device,
            Arc::new(LoadShape { stores: Vec::new() }),
        )
        .read_scripted(reading);
        let demand =
            crate::memory::ClaimDemand { device: byte_len, ..crate::memory::ClaimDemand::default() };
        let mut weights = ledgers
            .changes()
            .change(|keeping| ledgers.claim(&keeping.claims(), &device, CommittedKind::Load, demand))
            .expect("weights claim fits");
        let mut upload = ledgers
            .changes()
            .change(|keeping| ledgers.claim(&keeping.claims(), &device, CommittedKind::Upload, demand))
            .expect("upload window claim fits");

        // Consume 100% of `weights` (matching `ExpertBank::open_with_placement`).
        let resident_tensor = weights
            .allocate(&device, |charges| Tensor::zeros(charges, Element::f32(), &[elements]))
            .expect("resident weight fits in weights claim");

        // Allocating staging against exhausted `weights` fails with typed
        // `WeightImportError::Refused { contract: Contract::Upload, .. }`.
        let err = weights
            .allocate(&device, |charges| crate::resources::filled_import(&weight, &stored, charges))
            .expect_err("double-charging staging against exhausted weights claim must refuse");
        assert!(
            matches!(
                err,
                WeightImportError::Refused {
                    contract: seismic::Contract::Upload,
                    required,
                    available: 0,
                    ..
                } if required >= byte_len
            ),
            "expected typed Upload capacity refusal, got {err:?}"
        );

        // Allocating staging against `upload` (`CommittedKind::Upload`) succeeds
        // cleanly with 0 extra ledger room required.
        let staged = upload
            .allocate(&device, |upload_charges| {
                crate::resources::filled_import(&weight, &stored, upload_charges)
            })
            .expect("staging inside upload window must succeed with zero unclaimed room");
        assert_eq!(staged.byte_len(), byte_len);

        drop(staged);
        drop(resident_tensor);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fuse_row_scale_preserves_subnormal_tscale_and_slices() {
        // Elastic V2/V3 tscale * 2^-p can easily be ~1e-5 (below FP16 normal
        // min 6.1e-5); fusing tscale (F32) * f32(row_scale_f16) into resident
        // F32 must preserve exact F32 precision across full, row-offset
        // (fused gate/up split), and leading (EP expert shard) slices.
        let tscales = [1.25e-5_f32, 3.75e-5, 2.5e-4, 7.5e-6];
        let tscale_bytes: Vec<u8> = tscales.iter().flat_map(|v| v.to_le_bytes()).collect();
        // 4 experts x 6 stored rows (e.g. gate[0..3] + up[3..6]), exact F16 encodings.
        let f16_lut: [u16; 6] = [0x3800, 0x3A00, 0x3C00, 0x3D00, 0x3E00, 0x4000]; // 0.5, 0.75, 1.0, 1.25, 1.5, 2.0
        let mut row_bytes = Vec::new();
        for e in 0..4usize {
            for r in 0..6usize {
                row_bytes.extend_from_slice(&f16_lut[(e + r) % 6].to_le_bytes());
            }
        }

        // Case 1: Fused `up` half (rows 3..6 of 6) across all 4 experts.
        let up_plan = crate::WeightScalePlan {
            tensor: Some("blk.0.ffn_gate_up_exps.scale".into()),
            row_tensor: Some("blk.0.ffn_gate_up_exps.row_scale".into()),
            stacked: true,
            folded_per_expert: false,
            stored: 4,
            extent: 4,
            rows: 3,
            stored_rows: 6,
            row_offset: 3,
            row_permutation: Vec::new(),
            resident_bytes: 4 * 3 * 4,
        };
        let fused = fuse_row_scale_bytes(
            Some(&tscale_bytes),
            &row_bytes,
            &up_plan,
            &crate::mesh::AxisSlice::Full,
        )
        .unwrap();
        let vals: Vec<f32> = fused
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(vals.len(), 12);
        for e in 0..4usize {
            for r in 0..3usize {
                let want = tscales[e] * seismic::f16_to_f32(f16_lut[(e + 3 + r) % 6]);
                assert_eq!(vals[e * 3 + r].to_bits(), want.to_bits(), "up half e={e} r={r}");
            }
        }

        // Case 2: EP shard Leading { start: 1, len: 2 } over rows 0..3 (`gate` half).
        let shard_slice = crate::mesh::AxisSlice::Leading { start: 1, len: 2 };
        let gate_plan = crate::WeightScalePlan {
            tensor: Some("blk.0.ffn_gate_up_exps.scale".into()),
            row_tensor: Some("blk.0.ffn_gate_up_exps.row_scale".into()),
            stacked: true,
            folded_per_expert: false,
            stored: 4,
            extent: 2,
            rows: 3,
            stored_rows: 6,
            row_offset: 0,
            row_permutation: Vec::new(),
            resident_bytes: 2 * 3 * 4,
        };
        let sliced_tscale = slice_scale_bytes(&tscale_bytes, &gate_plan, &shard_slice).unwrap();
        let fused_shard =
            fuse_row_scale_bytes(Some(&sliced_tscale), &row_bytes, &gate_plan, &shard_slice).unwrap();
        let shard_vals: Vec<f32> = fused_shard
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(shard_vals.len(), 6);
        for local_e in 0..2usize {
            let global_e = 1 + local_e;
            for r in 0..3usize {
                let want = tscales[global_e] * seismic::f16_to_f32(f16_lut[(global_e + r) % 6]);
                assert_eq!(
                    shard_vals[local_e * 3 + r].to_bits(),
                    want.to_bits(),
                    "shard local_e={local_e} r={r}"
                );
            }
        }

        // Case 3: Periodic `PermuteRows` (e.g. rotary `half_split_rows`) + TP `Rows` slice.
        let order = vec![0u64, 2, 1, 3]; // [even..., odd...] for period 4
        let perm_f16: [u16; 8] = [0x3800, 0x3A00, 0x3C00, 0x3D00, 0x3E00, 0x4000, 0x4100, 0x4200];
        let perm_row_bytes: Vec<u8> = perm_f16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let perm_tscale = 0.25f32;
        let perm_plan = crate::WeightScalePlan {
            tensor: Some("blk.0.attn_q.scale".into()),
            row_tensor: Some("blk.0.attn_q.row_scale".into()),
            stacked: false,
            folded_per_expert: false,
            stored: 1,
            extent: 1,
            rows: 4,
            stored_rows: 8,
            row_offset: 0,
            row_permutation: order.clone(),
            resident_bytes: 4 * 4,
        };
        let perm_fused = fuse_row_scale_bytes(
            Some(&perm_tscale.to_le_bytes()),
            &perm_row_bytes,
            &perm_plan,
            &crate::mesh::AxisSlice::Rows { start: 4, len: 4 },
        )
        .unwrap();
        let perm_vals: Vec<f32> = perm_fused
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(perm_vals.len(), 4);
        for (i, &src_in_head) in order.iter().enumerate() {
            let want = perm_tscale * seismic::f16_to_f32(perm_f16[4 + src_in_head as usize]);
            assert_eq!(perm_vals[i].to_bits(), want.to_bits(), "perm head 1 lane {i}");
        }
    }
}
