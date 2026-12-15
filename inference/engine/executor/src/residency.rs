//! Authoritative device residency for family-neutral semantic weights.
//!
//! Artifact parsing supplies immutable stored slices. This module validates
//! their logical descriptor, imports them through the once-prepared execution
//! path, and owns the sole cache of resulting device tensors.

use crate::device_table::{
    DeviceTable, KeptRows, ResidentTable, TileRun, TileSource,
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
    DType, Device, Element, GgufScales, Grid, Tensor, TraceDetail, TracedSubmission,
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
    pub fn read(&self) -> Result<Vec<u8>, WeightImportError> {
        self.read_with_readers(&crate::mesh::NoSourceReaders)
    }

    pub(crate) fn read_with_readers(
        &self,
        readers: &dyn crate::mesh::SourceReaders,
    ) -> Result<Vec<u8>, WeightImportError> {
        let length = usize::try_from(self.nbytes)
            .map_err(|_| invalid("tensor exceeds the host address range"))?;
        crate::mesh::read_file_range(&self.source, self.offset, length, readers).map_err(invalid)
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
    pub fn read(&self) -> Result<Vec<u8>, WeightImportError> {
        self.read_with_readers(&crate::mesh::NoSourceReaders)
    }

    pub(crate) fn read_with_readers(
        &self,
        readers: &dyn crate::mesh::SourceReaders,
    ) -> Result<Vec<u8>, WeightImportError> {
        let length = usize::try_from(self.nbytes)
            .map_err(|_| invalid("scale grid exceeds the host address range"))?;
        crate::mesh::read_file_range(&self.source, self.offset, length, readers).map_err(invalid)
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
    pub(crate) fn read_with_readers(
        &self,
        readers: &dyn crate::mesh::SourceReaders,
    ) -> Result<crate::import_transforms::PartBytes, WeightImportError> {
        let length = usize::try_from(self.nbytes)
            .map_err(|_| invalid("stored part exceeds the host address range"))?;
        Ok(crate::import_transforms::PartBytes {
            bytes: crate::mesh::read_file_range(&self.source, self.offset, length, readers)
                .map_err(invalid)?,
            grid: self
                .grid
                .as_ref()
                .map(|g| g.read_with_readers(readers))
                .transpose()?,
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

    /// Additional byte ranges read alongside this tensor's primary range
    /// (companion scale grids, dense companions, and appended parts).
    pub(crate) fn companion_ranges(&self) -> Vec<(&Arc<FileSource>, u64, u64)> {
        let mut ranges = Vec::new();
        match self {
            Self::Dense {
                parts, companion, ..
            } => {
                if let Some(c) = companion {
                    ranges.push((&c.source, c.offset, c.nbytes));
                }
                for p in parts {
                    ranges.push((&p.source, p.offset, p.nbytes));
                    if let Some(g) = &p.grid {
                        ranges.push((&g.source, g.offset, g.nbytes));
                    }
                }
            }
            Self::GgmlBlocks { grid, parts, .. } => {
                if let Some(g) = grid {
                    ranges.push((&g.source, g.offset, g.nbytes));
                }
                for p in parts {
                    ranges.push((&p.source, p.offset, p.nbytes));
                    if let Some(g) = &p.grid {
                        ranges.push((&g.source, g.offset, g.nbytes));
                    }
                }
            }
        }
        ranges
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

    /// Construct a resident weight from an already-materialized dense tensor.
    #[doc(hidden)]
    pub fn from_tensor(descriptor: WeightDescriptor, tensor: Tensor) -> Self {
        Self {
            descriptor,
            tensor,
            scale: None,
            bound: None,
            table: ResidentTable::whole(),
        }
    }

    /// Construct a resident weight backed by a [`StoredTable`].
    #[doc(hidden)]
    pub fn from_stored_table(descriptor: WeightDescriptor, table: Arc<StoredTable>) -> Self {
        Self::stored(descriptor, table)
    }

    /// The weight of a streamed table: the slots that hold some of its
    /// rows, and the device table they are.
    fn streamed(descriptor: WeightDescriptor, table: Arc<DeviceTable>) -> Self {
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
    /// Tile conversions write preallocated slots and own no scratch.
    unallocating: seismic::Charges,
}

impl TileSource for TileImport {
    fn bring(&self, runs: &[TileRun<'_>], staging: &mut Tensor) -> Result<Option<seismic::kernel::PendingDispatch>, String> {
        let failed = |error: &dyn fmt::Display| format!("streamed table rows: {error}");
        let tiles = runs
            .iter()
            .flat_map(|run| run.tiles.iter().copied())
            .collect::<Vec<_>>();
        let tile = staging.extents()[0] / tiles.len() as u64;
        let tile_bytes = tile as usize * self.table.row_bytes();
        let mut bytes = vec![0; tiles.len() * tile_bytes];
        // Tiles that follow one another in the table are read together.
        let mut at = 0;
        while at < tiles.len() {
            let run = (at..tiles.len())
                .take_while(|next| tiles[*next] == tiles[at] + (*next - at) as u64 * tile)
                .count();
            self.table
                .gather_run(
                    tiles[at],
                    &mut bytes[at * tile_bytes..(at + run) * tile_bytes],
                )
                .map_err(|error| failed(&error))?;
            at += run;
        }
        staging
            .write_from_host(&bytes)
            .map_err(|error| failed(&error))?;
        // Every run's conversion is queued in one batch.
        let mut batch = self.unallocating.device().batch();
        let mut staged = 0;
        for run in runs {
            let rows = run.tiles.len() as u64 * tile;
            let source = staging
                .slice_leading(staged, staged + rows)
                .map_err(|error| failed(&error))?;
            // A streamed table has no packing bound.
            crate::programs::native_import::enqueue_tile(
                &self.import,
                &mut batch,
                &source,
                &run.slots,
            )
            .map_err(|error| failed(&error))?;
            staged += rows;
        }
        batch.submit_with_charges(&self.unallocating).map(Some).map_err(|error| failed(&error))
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
    /// Stored byte length in `source` (used for range-scoped `mincore` probing).
    source_range_len: u64,
    /// Additional ranges (companion scale grids, companions, appended parts)
    /// that may live on other shards and need staged cached readers.
    extra_ranges: Vec<(Arc<FileSource>, u64, u64)>,
    target: DType,
    /// Whether this tensor's bytes are directly sliceable from a whole-file
    /// read-only mapping (no host transforms, no axis slice, no planar grid or
    /// appended parts, and byte offset meets the upload representation's
    /// alignment).
    mappable: bool,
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
            let stored = tensor.stored();
            let (source, offset, source_range_len) = stored.file_range();
            let extra_ranges = stored
                .companion_ranges()
                .into_iter()
                .map(|(src, off, len)| (src.clone(), off, len))
                .collect();
            let mappable = can_slice_mapped_source(plan, stored, offset, source.size());
            ordered.push(OrderedImport {
                plan: plan.clone(),
                source: source.clone(),
                offset,
                source_range_len,
                extra_ranges,
                target: plan.resident.dtype().unwrap_or(activation),
                mappable,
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

/// Page-aligned mapping length for a file of `file_size` bytes on a host with
/// page size `page`. Returns `None` for empty files, zero page sizes, or
/// overflow past `usize::MAX`.
fn aligned_mapping_len(file_size: u64, page: usize) -> Option<usize> {
    if file_size == 0 || page == 0 {
        return None;
    }
    usize::try_from(file_size)
        .ok()?
        .checked_next_multiple_of(page)
}

#[cfg(unix)]
fn host_page_size() -> std::io::Result<usize> {
    // SAFETY: `sysconf(_SC_PAGESIZE)` reads an immutable OS constant.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    usize::try_from(page)
        .ok()
        .filter(|&size| size > 0)
        .ok_or_else(std::io::Error::last_os_error)
}

/// Read-only whole-file `mmap(MAP_SHARED)` owner whose `Drop` calls `munmap`.
/// Held inside an `Arc` retained by Metal's `MTLBuffer` deallocator block
/// (`seismic::HostRegion`), guaranteeing `munmap` never runs before every GPU
/// command buffer referencing the mapping has completed.
#[cfg(unix)]
struct MappedFile {
    pointer: std::ptr::NonNull<u8>,
    len: usize,
}

#[cfg(unix)]
unsafe impl Send for MappedFile {}
#[cfg(unix)]
unsafe impl Sync for MappedFile {}

#[cfg(unix)]
impl MappedFile {
    fn open(file: &std::fs::File, file_size: u64) -> std::io::Result<Self> {
        use std::os::fd::AsRawFd;
        let page = host_page_size()?;
        let len = aligned_mapping_len(file_size, page).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "file size cannot be page-aligned for mmap",
            )
        })?;
        // SAFETY: `file` is a valid open regular file descriptor; mapping
        // `[0, len)` read-only `MAP_SHARED` maps all pages covering `file_size`
        // with OS zero-padding in the final partial page, and `Drop` unmaps
        // the exact same `(pointer, len)`.
        let mapped = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if mapped == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        let pointer = std::ptr::NonNull::new(mapped.cast::<u8>()).ok_or_else(|| {
            unsafe { libc::munmap(mapped, len) };
            std::io::Error::other("mmap returned a null pointer")
        })?;
        Ok(Self { pointer, len })
    }
}

#[cfg(unix)]
impl Drop for MappedFile {
    fn drop(&mut self) {
        // SAFETY: `(self.pointer, self.len)` came directly from `libc::mmap`
        // in `MappedFile::open` and is unmapped once on final owner drop.
        unsafe {
            libc::munmap(self.pointer.as_ptr().cast(), self.len);
        }
    }
}

/// Authoritative per-file resident-weight loading policy selected from the OS
/// page-cache residency probe (`seismic_io::OpenFile::is_warm`) and backend
/// capabilities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FileImportPolicy {
    /// Warm unified-memory / host-addressable backend (`Metal` UMA or `Cpu`,
    /// `>= 80%` cached in OS page cache, mapped length within
    /// `max_allocation_bytes`): wrap the whole file once via
    /// `ReadOnlyMappedRegion` (`newBufferWithBytesNoCopy` on Metal;
    /// `MADV_SEQUENTIAL` + `MADV_WILLNEED` + `MADV_POPULATE_READ` on Linux CPU
    /// so PTEs are bulk-populated during load rather than deferred into
    /// first-token TTFT) for zero-copy weight import.
    WholeFileMapped,
    /// Warm OS page cache (`>= 80%` cached) where whole-file mapping is
    /// unavailable (discrete CUDA/Vulkan, no mappable tensors on the shard, or
    /// file > `max_allocation_bytes`): read through `Through::Cache` (`pread`
    /// at RAM bandwidth instead of `O_DIRECT`).
    CachedReader,
    /// Cold file (`< 80%` cached): stream through `FileSource`'s default
    /// uncached reader (`O_DIRECT` + `io_uring` on Linux, `F_NOCACHE` on macOS).
    UncachedStreaming,
}

fn select_file_import_policy(
    backend: seismic::BackendName,
    residency: seismic_io::CacheResidency,
    has_mappable: bool,
    mapped_len: Option<u64>,
    max_allocation_bytes: u64,
) -> FileImportPolicy {
    if !residency.is_warm() {
        return FileImportPolicy::UncachedStreaming;
    }
    if has_mappable
        && matches!(
            backend,
            seismic::BackendName::Metal | seismic::BackendName::Cpu
        )
        && mapped_len.is_some_and(|len| len > 0 && len <= max_allocation_bytes)
    {
        FileImportPolicy::WholeFileMapped
    } else {
        FileImportPolicy::CachedReader
    }
}

/// Whether `plan` / `stored` can be sliced directly out of a whole-file
/// `ReadOnlyMappedRegion` with zero staging copy.
fn can_slice_mapped_source(
    plan: &WeightPlan,
    stored: &Stored,
    offset: u64,
    file_size: u64,
) -> bool {
    if plan.host_prepared()
        || !plan.slice.is_full()
        || plan.source.is_planar()
        || !stored.parts().is_empty()
        || stored.companion().is_some()
        || stored.grid().is_some()
    {
        return false;
    }
    let (_, _, length) = stored.file_range();
    if length != plan.source_bytes
        || offset
            .checked_add(length)
            .is_none_or(|end| end > file_size)
    {
        return false;
    }
    let Ok(extents) = crate::resources::source_extents(plan) else {
        return false;
    };
    seismic::ReadOnlyMappedRegion::keeps_alignment(plan.upload, &extents, offset).unwrap_or(false)
}

enum FileImportMode {
    WholeFileMapped {
        region: seismic::ReadOnlyMappedRegion,
        file_size: u64,
        /// Optional cached reader for non-mappable staged neighbors (e.g.
        /// host-prepared, sliced, or unaligned tensors) on the same warm shard
        /// so they also read through the OS page cache instead of falling back
        /// to the uncached default source.
        staged_reader: Option<crate::mesh::BoundSourceReader>,
    },
    CachedReader(crate::mesh::BoundSourceReader),
    UncachedStreaming,
}

struct FileImportEntry {
    /// Keeps the `FileSource` allocation live so its pointer key in
    /// [`ImportFileAccess::modes`] can never dangle or be reused.
    _source: Arc<FileSource>,
    mode: FileImportMode,
}

/// Per-component file access strategy created once at the start of
/// `preload_component` and dropped when the component finishes loading (after
/// every GPU batch referencing any `WholeFileMapped` region has completed).
///
/// Every optimization probe (`mincore`, whole-file `mmap`, `ReadOnlyMappedRegion`,
/// and `CachePolicy::Cached` reader) is strictly non-fatal: if any probe or
/// setup fails, it logs a warning and degrades cleanly to bounded streaming
/// without ever failing model loading.
struct ImportFileAccess {
    modes: HashMap<*const FileSource, FileImportEntry>,
}

struct ShardSummary<'a> {
    source: &'a Arc<FileSource>,
    ranges: Vec<(u64, u64)>,
    has_mappable: bool,
    has_staged: bool,
}

impl ImportFileAccess {
    fn for_items(device: &Device, ordered: &[OrderedImport]) -> Self {
        let mut shards: HashMap<*const FileSource, ShardSummary<'_>> = HashMap::new();
        for item in ordered {
            let entry = shards.entry(item.file()).or_insert_with(|| ShardSummary {
                source: &item.source,
                ranges: Vec::new(),
                has_mappable: false,
                has_staged: false,
            });
            entry.ranges.push((item.offset, item.source_range_len));
            if item.mappable {
                entry.has_mappable = true;
            } else {
                entry.has_staged = true;
            }
            for (extra_source, extra_offset, extra_len) in &item.extra_ranges {
                let extra_entry = shards
                    .entry(Arc::as_ptr(extra_source))
                    .or_insert_with(|| ShardSummary {
                        source: extra_source,
                        ranges: Vec::new(),
                        has_mappable: false,
                        has_staged: false,
                    });
                extra_entry.ranges.push((*extra_offset, *extra_len));
                extra_entry.has_staged = true;
            }
        }

        let backend = device.backend();
        let max_alloc = device.info().limits().max_allocation.reported().value;
        #[cfg(unix)]
        let page = host_page_size().ok();
        #[cfg(not(unix))]
        let page: Option<usize> = None;

        let mut modes = HashMap::with_capacity(shards.len());
        for (key, shard) in shards {
            let open_file: &seismic_io::OpenFile = (**shard.source).as_ref();
            let shard_source = shard.source.clone();
            let mode = Self::resolve_shard_mode(
                open_file,
                &shard.ranges,
                shard.has_mappable,
                shard.has_staged,
                backend,
                page,
                max_alloc,
                |file, file_size| Self::open_whole_file_region(device, file, file_size),
                || {
                    crate::mesh::BoundSourceReader::open(
                        shard_source.clone(),
                        seismic_io::CachePolicy::Cached,
                    )
                },
            );
            modes.insert(
                key,
                FileImportEntry {
                    _source: shard.source.clone(),
                    mode,
                },
            );
        }
        Self { modes }
    }

    #[cfg(unix)]
    fn open_whole_file_region(
        device: &Device,
        open_file: &seismic_io::OpenFile,
        file_size: u64,
    ) -> Result<seismic::ReadOnlyMappedRegion, String> {
        let mapped = Arc::new(
            MappedFile::open(open_file.file(), file_size).map_err(|error| error.to_string())?,
        );
        // On CPU, touching an unpopulated multi-GB mmap across worker threads
        // triggers sequential minor/major page faults and mmap_lock contention
        // (e.g. 1.69 s -> 6.89 s on Linux). Advise sequential + willneed (and
        // MADV_POPULATE_READ on Linux 5.14+ to prefault PTEs in bulk) so CPU
        // WholeFileMapped runs at true warm mmap floor.
        if device.backend() == seismic::BackendName::Cpu {
            unsafe {
                let ptr = mapped.pointer.as_ptr().cast::<libc::c_void>();
                let _ = libc::madvise(ptr, mapped.len, libc::MADV_SEQUENTIAL);
                let _ = libc::madvise(ptr, mapped.len, libc::MADV_WILLNEED);
                #[cfg(target_os = "linux")]
                {
                    // `MADV_POPULATE_READ` (Linux 5.14+ UAPI constant 22); older
                    // kernels harmlessly return EINVAL which is ignored.
                    const MADV_POPULATE_READ: libc::c_int = 22;
                    let _ = libc::madvise(ptr, mapped.len, MADV_POPULATE_READ);
                }
            }
        }
        // SAFETY: `mapped` owns a read-only `MAP_SHARED` file mapping of
        // `mapped.len` page-aligned bytes; passing `mapped.clone()` as `owner`
        // keeps the mapping live until Metal's `MTLBuffer` deallocator runs.
        let host_region =
            unsafe { seismic::HostRegion::new(mapped.pointer, mapped.len, mapped.clone()) };
        seismic::ReadOnlyMappedRegion::new(device, host_region).map_err(|error| error.to_string())
    }

    #[cfg(not(unix))]
    fn open_whole_file_region(
        _device: &Device,
        _open_file: &seismic_io::OpenFile,
        _file_size: u64,
    ) -> Result<seismic::ReadOnlyMappedRegion, String> {
        Err("whole-file mmap requires unix".into())
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_shard_mode(
        open_file: &seismic_io::OpenFile,
        ranges: &[(u64, u64)],
        has_mappable: bool,
        has_staged: bool,
        backend: seismic::BackendName,
        page: Option<usize>,
        max_alloc: u64,
        open_region: impl FnOnce(&seismic_io::OpenFile, u64) -> Result<seismic::ReadOnlyMappedRegion, String>,
        open_cached_reader: impl Fn() -> Result<crate::mesh::BoundSourceReader, seismic_io::Error>,
    ) -> FileImportMode {
        let file_size = open_file.size();
        let residency = match open_file.cache_residency(ranges) {
            Ok(residency) => residency,
            Err(error) => {
                tracing::warn!(
                    path = %open_file.path().display(),
                    error = %error,
                    "page-cache residency probe failed; falling back to uncached streaming"
                );
                seismic_io::CacheResidency::Unknown
            }
        };
        let mapped_len = page
            .and_then(|page| aligned_mapping_len(file_size, page))
            .map(|len| len as u64);
        let policy = select_file_import_policy(
            backend,
            residency,
            has_mappable,
            mapped_len,
            max_alloc,
        );
        match policy {
            FileImportPolicy::WholeFileMapped => match open_region(open_file, file_size) {
                Ok(region) => {
                    let staged_reader = if has_staged {
                        match open_cached_reader() {
                            Ok(reader) => Some(reader),
                            Err(error) => {
                                tracing::warn!(
                                    path = %open_file.path().display(),
                                    error = %error,
                                    "cached reader for staged neighbors failed; neighbors will stream uncached"
                                );
                                None
                            }
                        }
                    } else {
                        None
                    };
                    FileImportMode::WholeFileMapped {
                        region,
                        file_size,
                        staged_reader,
                    }
                }
                Err(error) => {
                    tracing::warn!(
                        path = %open_file.path().display(),
                        error = %error,
                        "whole-file read-only mapping failed; falling back to cached/streaming reads"
                    );
                    match open_cached_reader() {
                        Ok(reader) => FileImportMode::CachedReader(reader),
                        Err(reader_error) => {
                            tracing::warn!(
                                path = %open_file.path().display(),
                                error = %reader_error,
                                "cached reader fallback failed; falling back to uncached streaming"
                            );
                            FileImportMode::UncachedStreaming
                        }
                    }
                }
            },
            FileImportPolicy::CachedReader => match open_cached_reader() {
                Ok(reader) => FileImportMode::CachedReader(reader),
                Err(error) => {
                    tracing::warn!(
                        path = %open_file.path().display(),
                        error = %error,
                        "cached reader setup failed; falling back to uncached streaming"
                    );
                    FileImportMode::UncachedStreaming
                }
            },
            FileImportPolicy::UncachedStreaming => FileImportMode::UncachedStreaming,
        }
    }

    fn has_whole_file_mapping(&self, file: *const FileSource) -> bool {
        matches!(
            self.modes.get(&file).map(|entry| &entry.mode),
            Some(FileImportMode::WholeFileMapped { .. })
        )
    }

    fn cached_reader(&self, file: *const FileSource) -> Option<&crate::mesh::BoundSourceReader> {
        match self.modes.get(&file).map(|entry| &entry.mode) {
            Some(FileImportMode::CachedReader(reader)) => Some(reader),
            Some(FileImportMode::WholeFileMapped { staged_reader, .. }) => staged_reader.as_ref(),
            _ => None,
        }
    }

    /// Slice a zero-copy tensor view for `(plan, stored)` when its file is
    /// whole-file mapped and the tensor's layout/alignment permit direct
    /// zero-copy access.
    fn mapped_tensor(
        &self,
        plan: &WeightPlan,
        stored: &Stored,
    ) -> Result<Option<Tensor>, WeightImportError> {
        let (source, offset, _) = stored.file_range();
        let Some(FileImportMode::WholeFileMapped {
            region, file_size, ..
        }) = self.modes.get(&Arc::as_ptr(source)).map(|entry| &entry.mode)
        else {
            return Ok(None);
        };
        if !can_slice_mapped_source(plan, stored, offset, *file_size) {
            return Ok(None);
        }
        let extents = crate::resources::source_extents(plan)
            .map_err(|error| WeightImportError::of_allocation(seismic::Contract::DeviceOnly, error))?;
        let tensor = region
            .tensor(plan.upload, &extents, offset)
            .map_err(|error| WeightImportError::allocating(seismic::Contract::DeviceOnly, &error))?;
        Ok(Some(tensor))
    }
}

impl crate::mesh::SourceReaders for ImportFileAccess {
    fn bound_reader_for(&self, source: &FileSource) -> Option<&crate::mesh::BoundSourceReader> {
        self.cached_reader(source as *const FileSource)
    }
}

/// One submitted import batch executing on the device while the host prepares
/// and reads the next batch into the other half of the upload window.
struct InFlightImportBatch {
    completion: seismic::kernel::PendingDispatch,
    pending: Vec<(
        ResidencyKey,
        WeightDescriptor,
        Option<Tensor>,
        ValidatedImportLaunch,
    )>,
    staged_bytes: u64,
    trace: Option<(usize, Vec<(String, String, u64)>, seismic::SubmissionTrace)>,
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
pub(crate) struct Imports(Arc<std::sync::Mutex<HashMap<ResidencyKey, Imported>>>);

impl Imports {
    fn get(&self, key: &ResidencyKey) -> Option<ResidentWeight> {
        self.0
            .lock()
            .expect("residency imports lock is never poisoned")
            .get(key)
            .map(|imported| imported.weight.clone())
    }

    /// Cache `weight`, `importer`'s import: its bytes as imported.
    fn insert(&self, key: ResidencyKey, weight: ResidentWeight, importer: Importer) -> u64 {
        let bytes = weight.storage_bytes();
        let stagings = weight.table.staging_bytes();
        self.0
            .lock()
            .expect("residency imports lock is never poisoned")
            .insert(key, Imported { weight, importer, stagings });
        bytes
    }

    /// The bytes of `importer`'s imports ([`Imported`]). Tied roles share
    /// one key and one allocation; a failed component import may leave a
    /// partial set, which this still counts exactly.
    pub(crate) fn bytes(&self, importer: Importer) -> Result<u64, &'static str> {
        self.0
            .lock()
            .expect("residency imports lock is never poisoned")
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
        self.0
            .lock()
            .expect("residency imports lock is never poisoned")
            .retain(|_, imported| imported.importer != importer);
    }

    /// Snapshot all `ResidentTable::Whole` weights owned by `importer` into
    /// host byte buffers without mutating the cache. Returns `Ok(None)` if any
    /// weight owned by `importer` is streamed/stored (not parkable) or if
    /// `importer` owns no weights.
    fn snapshot_whole_to_host(
        &self,
        importer: Importer,
    ) -> Result<Option<(Vec<(ResidencyKey, ParkedWeight)>, u64)>, crate::ResidencyError> {
        let map = self
            .0
            .lock()
            .expect("residency imports lock is never poisoned");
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
        self.0
            .lock()
            .expect("residency imports lock is never poisoned")
            .len()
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
    /// The changes of the load's ledgers' scope, which the expert bank
    /// holds each memory change of with its record from its open
    /// (`memory::ledger::Changing`).
    changes: std::sync::Arc<crate::memory::ledger::Changes>,
    /// The device ledgers captured for target bank creation so callers like
    /// `ShardedMeshExecutor` can start deferred/planned host-tier backing on
    /// the rank's `ExpertBank` without re-opening ledgers.
    ledgers: Option<crate::memory::ledger::DeviceLedgers>,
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
            ledgers.changes().clone(),
            Some(ledgers.clone()),
            None,
            pools,
        )
    }

    /// Construct a target residency store for the two-phase streamed-bank
    /// import (`load_target_without_bank` -> `release_upload` ->
    /// `prepare_target_bank` -> `open_target_bank`): `weights` holds only
    /// non-banked target weights beside the transient upload window, so bank
    /// record and host-tier splits happen later on the bank's own `Held` claim.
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
            ledgers.changes().clone(),
            Some(ledgers.clone()),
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

    /// The store of a component that opens no expert bank (the vision
    /// tower's): its plan holds none, so no bank opens through it, with or
    /// without a host tier's backing.
    pub fn for_component(
        device: Rc<Device>,
        programs: Rc<crate::native::AttestedPrograms>,
        execution: ExecutionPlan,
        domain: ResourceDomainId,
        changes: std::sync::Arc<crate::memory::ledger::Changes>,
        pools: crate::experts::LoadPools,
    ) -> Result<Self, WeightImportError> {
        Self::make(device, programs, execution.without_expert_bank(), domain, changes, None, None, pools)
    }

    #[allow(clippy::too_many_arguments)]
    fn make(
        device: Rc<Device>,
        programs: Rc<crate::native::AttestedPrograms>,
        execution: ExecutionPlan,
        domain: ResourceDomainId,
        changes: std::sync::Arc<crate::memory::ledger::Changes>,
        ledgers: Option<crate::memory::ledger::DeviceLedgers>,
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
            changes,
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

    /// Device ledgers captured when this store was opened for a target bank.
    pub(crate) fn ledgers(&self) -> Option<&crate::memory::ledger::DeviceLedgers> {
        self.ledgers.as_ref()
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
        // The load owns slots, directory, staging and any slab address table.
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
    ) -> Result<Arc<DeviceTable>, WeightImportError> {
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
        let import = self.programs.import_entry(plan).map_err(|error| invalid(error.to_string()))?;
        let table = DeviceTable::new(
            charges,
            plan.resident,
            table.source(),
            streamed.table_rows,
            &plan.shape[1..],
            plan.shape[0],
            streamed.staging_rows,
            flights,
            streamed.directory,
            Box::new(TileImport {
                import,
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
        let table = Arc::new(table);
        crate::settle::owe_shared(Arc::downgrade(&table));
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
        // Each streamed layer's bank lines, which the bank completes with its
        // CPU pool's and landings' (`ExpertBank::lines`); the load's pricing
        // adds what the measurement job stored (`assessment::host_lines`).
        let lines = crate::assessment::BankLines::of_bank(plan).map_err(|error| invalid(error.to_string()))?;
        let load = self.execution.load();
        let expert_output_norms: Vec<Option<Arc<[f32]>>> = sites
            .iter()
            .enumerate()
            .map(|(index, site)| {
                if !site.as_ref().is_some_and(|site| site.needs_expert_output_norm()) {
                    return Ok(None);
                }
                let scope = plan.layers()[index].scope;
                let role = WeightRole {
                    scope,
                    kind: magnitude_family_contracts::WeightKind::ExpertOutputNorm,
                };
                let is_draft = plan.layers()[index].is_draft();
                let weight = load
                    .weights()
                    .find(|weight| weight.role == role)
                    .ok_or_else(|| invalid(format!("streamed layer {index}'s CPU site has expert_output_norm without a planned weight")))?;
                let source_artifact = if is_draft {
                    draft.ok_or_else(|| invalid("a banked draft layer has no draft artifact"))?
                } else {
                    artifact
                };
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
                    let source_artifact = match weight.role.scope {
                        magnitude_family_contracts::WeightScope::DraftSublayer(_) => {
                            draft.ok_or_else(|| invalid("a banked draft layer has no draft artifact"))?
                        }
                        _ => artifact,
                    };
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
            lines,
            &self.cpu_site,
            self.pools.clone(),
            (self.changes.clone(), self.host_backing.take()),
            place_process,
            home_importer,
        )?;
        // Each stack through the entry a resident load imports it with, from
        // a read around the file cache: no expert byte stays in it. For an
        // elastic bank that grew whole after `release_upload()` (`!plan.resident`),
        // import in bounded chunks so temporary upload memory stays small.
        if plan.whole() {
            bank.import_whole(&mut |weight, records, record_at| {
                let entry = self.programs.import_entry(weight).map_err(|error| error.to_string())?;
                let source_artifact = match weight.role.scope {
                    magnitude_family_contracts::WeightScope::DraftSublayer(_) => {
                        draft.ok_or_else(|| "a banked draft layer has no draft artifact".to_owned())?
                    }
                    _ => artifact,
                };
                let stored = Stored::from_gguf(source_artifact, &weight.descriptor).map_err(|error| error.to_string())?;
                let run_import = |import_charges: &seismic::Charges| -> Result<(), String> {
                    if plan.resident {
                        let source = crate::resources::filled_import(weight, &stored, import_charges)
                            .map_err(|error| error.to_string())?;
                        crate::programs::native_import::import_records(
                            &entry,
                            import_charges,
                            &source,
                            records.extents(),
                            record_at,
                        )
                        .map_err(|error| error.to_string())
                    } else {
                        crate::programs::native_import::import_whole_bounded(
                            &entry,
                            import_charges,
                            weight,
                            &stored,
                            records,
                            record_at,
                        )
                    }
                };
                match self.upload.borrow_mut().as_mut() {
                    Some(upload) => upload.allocate(&self.device, run_import),
                    None => run_import(charges),
                }
            })
            .map_err(invalid)?;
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

    /// Imports a dense weight into the element its admitted plan chose.
    pub(crate) fn import_gguf_planned(
        &mut self,
        charges: &seismic::Charges,
        artifact: &GgufArtifact,
        descriptor: &WeightDescriptor,
    ) -> Result<ResidentWeight, WeightImportError> {
        let target = self
            .execution
            .weights()
            .find(|weight| {
                weight.component.identity == artifact.identity()
                    && matches_planned_descriptor(weight, descriptor)
            })
            .and_then(|weight| weight.resident.dtype())
            .ok_or_else(|| {
                invalid(format!(
                    "weight {:?} has no dense element in the admitted WeightPlan",
                    descriptor.name
                ))
            })?;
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
        self.prepare_gguf_with_access(charges, artifact, descriptor, target, None)
    }

    fn prepare_gguf_with_access(
        &self,
        charges: &seismic::Charges,
        artifact: &GgufArtifact,
        descriptor: &WeightDescriptor,
        target: DType,
        file_access: Option<&ImportFileAccess>,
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
                        crate::import_transforms::scaled_activations(descriptor),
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
        let tensor = if planned.resident.has_zero_canonical_padding(&planned.shape) {
            // SAFETY: every byte encodes a logical element and the import
            // writes all elements before publishing the resident weight.
            unsafe { Tensor::uninitialized(charges, planned.resident, &planned.shape) }
        } else {
            Tensor::zeros(charges, planned.resident, &planned.shape)
        }
        .map_err(|error| WeightImportError::allocating(seismic::Contract::DeviceOnly, &error))?;
        let destination = ResidentWeightSlot::new(&planned, charges, tensor)
            .map_err(WeightImportError::Invariant)?;
        let workspace = if let Some(mapped) = file_access
            .map(|access| access.mapped_tensor(&planned, stored))
            .transpose()?
            .flatten()
        {
            ResourceAllocator::mapped_import_workspace(
                &self.execution,
                &planned,
                &self.device,
                self.domain.clone(),
                mapped,
            )
        } else {
            let allocate_workspace = |charges: &seismic::Charges| {
                ResourceAllocator::import_workspace(
                    &self.execution,
                    &planned,
                    charges,
                    self.domain.clone(),
                )
            };
            match self.upload.borrow_mut().as_mut() {
                Some(upload) => upload.allocate(&self.device, allocate_workspace),
                None => allocate_workspace(charges),
            }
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

    fn finish_in_flight(
        &mut self,
        in_flight: InFlightImportBatch,
        report: &mut ImportReport,
    ) -> Result<(), WeightImportError> {
        let waiting = Instant::now();
        in_flight.completion.wait().map_err(|error| {
            WeightImportError::Completion(crate::DeviceError::from_dispatch(error))
        })?;
        report.waiting += waiting.elapsed();
        if let Some((batch_index, traced_weights, trace)) = in_flight.trace {
            match trace.collect() {
                Ok(submissions) => {
                    report_timed_import(batch_index, &traced_weights, &submissions)
                }
                Err(error) => eprintln!("magnitude-engine: import trace failed: {error}"),
            }
        }
        let publishing = Instant::now();
        for (key, descriptor, scale, launch) in in_flight.pending {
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
        Ok(())
    }

    /// Import one component in source-file order. Whole adjacent tensors
    /// share one ordered native submission, with Stage 1 (host I/O & batch
    /// preparation of batch `i+1`) overlapped with Stage 2 (GPU repack of
    /// batch `i`) while keeping total live staged upload bytes strictly within
    /// `ImportPlan::peak_bytes()`. Semantic assembly below then reads the
    /// completed weights from the sole cache.
    fn preload_component(
        &mut self,
        charges: &seismic::Charges,
        artifact: &GgufArtifact,
        weights: &[WeightPlan],
        activation: DType,
    ) -> Result<(), WeightImportError> {
        if weights.is_empty() {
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
        // Probe OS page-cache residency once per shard (scoped to imported
        // resident ranges) and open whole-file read-only Metal mappings (warm
        // UMA with eligible direct tensors) or cached readers (warm Linux).
        let file_access = ImportFileAccess::for_items(&self.device, &ordered);
        // The same source bound drives admission and batching. Whole
        // streamed tables, banked expert stacks, and weights already resident
        // from the target never enlarge this bound.
        let imports = ImportPlan::new(ordered.iter().map(|item| &item.plan));
        let total_cap = imports.peak_bytes();
        let max_window = self.device.backing_bytes_for_allocation(total_cap);
        // Split the admitted upload window into two halves so batch `i` (on
        // GPU) and batch `i+1` (staging I/O) overlap without ever exceeding
        // `max_window`.
        let pipeline_target = (max_window / 2).max(1);
        let mut report = ImportReport::default();
        // Measurement only: timed Metal encoders change the device path, so
        // these numbers attribute work but are not production load timings.
        let trace_batch = std::env::var("MAGNITUDE_TRACE_IMPORT_BATCH")
            .ok()
            .and_then(|value| value.parse::<usize>().ok());
        let mut in_flight: Option<InFlightImportBatch> = None;
        let mut first = 0;

        let result: Result<(), WeightImportError> = (|| {
            while first < ordered.len() {
                let batch_index = report.batches;
                let tracing_this_batch = trace_batch == Some(batch_index);
                let first_staged = if ordered[first].mappable
                    && file_access.has_whole_file_mapping(ordered[first].file())
                {
                    0
                } else {
                    self.device
                        .backing_bytes_for_allocation(ordered[first].plan.source_bytes)
                };
                // If the next weight cannot coexist with the in-flight batch's
                // staged upload workspaces (or we are tracing this batch in
                // isolation), drain `in_flight` first to free its upload bytes.
                if let Some(active) = &in_flight {
                    if tracing_this_batch
                        || active.staged_bytes.saturating_add(first_staged) > max_window
                    {
                        let active = in_flight.take().expect("checked Some");
                        self.finish_in_flight(active, &mut report)?;
                    }
                }
                let in_flight_staged = in_flight.as_ref().map_or(0, |active| active.staged_bytes);
                let remaining_window = max_window.saturating_sub(in_flight_staged);
                let staged_cap = remaining_window.min(pipeline_target);
                let batch_len = imports
                    .batch_within(
                        ordered[first..].iter().map(|item| {
                            let staged = if item.mappable
                                && file_access.has_whole_file_mapping(item.file())
                            {
                                0
                            } else {
                                self.device
                                    .backing_bytes_for_allocation(item.plan.source_bytes)
                            };
                            (item.file(), staged, item.plan.source_bytes)
                        }),
                        staged_cap,
                        total_cap,
                    )
                    .expect("the remaining import sources are nonempty");
                let last = first + batch_len;
                report.batches += 1;
                let mut batch = charges.device().batch();
                let mut pending = Vec::new();
                let mut traced_weights = Vec::new();
                let mut batch_staged_bytes = 0u64;
                // Stage 1: prepare workspaces & fill staged sources (CPU / I/O)
                // while `in_flight` (batch `i-1`) runs on the device.
                let preparing = Instant::now();
                for item in &ordered[first..last] {
                    match self.prepare_gguf_with_access(
                        charges,
                        artifact,
                        &item.plan.descriptor,
                        item.target,
                        Some(&file_access),
                    )? {
                        ImportPreparation::Resident(_) => {}
                        ImportPreparation::Pending {
                            key,
                            descriptor,
                            scale,
                            launch,
                            program,
                        } => {
                            let launch = program
                                .enqueue_with_readers(&mut batch, launch, &file_access)
                                .map_err(|(error, _)| WeightImportError::Submit(error))?;
                            batch_staged_bytes = batch_staged_bytes.saturating_add(
                                self.device.backing_bytes_for_allocation(launch.staged_bytes()),
                            );
                            if tracing_this_batch {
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
                    let trace = if tracing_this_batch {
                        match self.device.trace_submissions(TraceDetail::Launches) {
                            Ok(trace) => Some((batch_index, traced_weights, trace)),
                            Err(error) => {
                                eprintln!(
                                    "magnitude-engine: import trace unavailable: {error}"
                                );
                                None
                            }
                        }
                    } else {
                        None
                    };
                    // Stage 2: submit batch `i` immediately so the device stays
                    // fed with zero bubble, then wait on & retire batch `i-1`
                    // (releasing its upload workspaces before batch `i+1`).
                    let submitting = Instant::now();
                    let completion = batch.submit_with_charges(charges).map_err(|error| {
                        WeightImportError::Submit(SubmitError::from_dispatch(error))
                    })?;
                    report.submitting += submitting.elapsed();
                    let prev = in_flight.replace(InFlightImportBatch {
                        completion,
                        pending,
                        staged_bytes: batch_staged_bytes,
                        trace,
                    });
                    if let Some(prev) = prev {
                        self.finish_in_flight(prev, &mut report)?;
                    }
                    if tracing_this_batch {
                        if let Some(traced) = in_flight.take() {
                            self.finish_in_flight(traced, &mut report)?;
                        }
                    }
                }
                first = last;
            }
            if let Some(active) = in_flight.take() {
                self.finish_in_flight(active, &mut report)?;
            }
            Ok(())
        })();

        // Ensure no submitted batch is abandoned if a later batch fails.
        if result.is_err() {
            if let Some(active) = in_flight.take() {
                let _ = active.completion.wait();
            }
        }
        result?;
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
        observer(0, total);
        self.import_progress = Some(ImportProgress {
            completed: 0,
            total,
            observer,
        });
        let target = self
            .preload_components(
                charges,
                package,
                &weights,
                crate::resident_weights::activation_dtype(definition.decoder.activation_dtype),
            )
            .map_err(crate::ResidencyError::from)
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
        self.ledgers = Some(ledgers.clone());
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
        crate::mesh::AxisSlice::Leading { start, len } if scale.extent == len => {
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

/// A weight's resident second-level scale (`WeightPlan::scale`) on `device`:
/// its stored F32 values, one per matrix (a stored single value repeated per
/// matrix of a stack), uploaded as they are. A banked expert stack's is its
/// bank's.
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
    let descriptor = WeightDescriptor::stored(scale.tensor.as_str(), [scale.stored]);
    let Stored::Dense { tensor: stored, .. } = Stored::from_gguf(artifact, &descriptor)? else {
        return Err(invalid(format!(
            "second-level scale {:?} is not stored dense",
            scale.tensor
        )));
    };
    if stored.dtype != DType::F32 || stored.shape != [scale.stored] {
        return Err(invalid(format!(
            "second-level scale {:?} differs from the admitted WeightPlan",
            scale.tensor
        )));
    }
    let values = stored.read()?;
    let bytes = slice_scale_bytes(&values, scale, slice)?;
    Tensor::from_host(charges, Element::f32(), &[scale.extent], &bytes)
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
        dtype => Element::f32()
            .repack_host(Element::dense(dtype), &stored.shape, &bytes)
            .ok_or_else(|| {
                invalid(format!(
                    "expert output norm {:?} has unsupported dtype {dtype:?}",
                    weight.descriptor.name
                ))
            })?,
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

    /// Drop the imports the component brought into its cache; another
    /// component's it found there stay resident with their storage identity.
    pub fn unload(&self) {
        if matches!(&*self.cached.borrow(), Some(Ok(_))) {
            *self.cached.borrow_mut() = None;
        }
        let store = self.store.borrow();
        // The import's free and its claims' release are one change.
        store.changes.clone().change(|_| {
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
        store.changes.clone().change(|_| {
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
                store.changes.clone().change(|_| {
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

    /// Import the component under `held`, the claims of the bytes its
    /// import brings into its cache, kept until [`Self::unload`], and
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
            *self.claims.borrow_mut() = held.into_claims();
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
                store.changes.clone().change(|_| {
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
                        tensor: "ngram.scale".into(),
                        stored: 1,
                        extent: 1,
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
                tensor: "blk.0.ffn_up_exps.scale".into(),
                stored: 4,
                extent: 4,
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

        // `WeightKind::ExpertDown` scale (`expert_scale`) is folded at router
        // selection before E-split route filtering, so `Leading` slice preserves
        // full `[global_E]` scale extent and reads `[0..global_E)`.
        let mut down_plan = full_plan;
        down_plan.role.kind = WeightKind::ExpertDown;
        let sliced_down = down_plan
            .sliced(slice, magnitude_artifacts::gguf::Encoding::F16, None)
            .expect("Leading slice on ExpertDown");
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
    }

    #[test]
    fn import_initialization_follows_the_physical_layout() {
        assert!(Element::bf16().has_zero_canonical_padding(&[1, 17, 33]));
        assert!(Element::f32().has_zero_canonical_padding(&[4, 128, 256]));
        for layout in [seismic::Layout::Mma16, seismic::Layout::Rows8, seismic::Layout::Rows16] {
            let element = Element::stored("q4k", layout).unwrap();
            assert!(element.has_zero_canonical_padding(&[1, 256, 4096]));
            assert_eq!(
                element.has_zero_canonical_padding(&[1, 17, 4096]),
                element.tile_rows() == 1,
            );
        }
    }

    #[test]
    fn whole_file_mmap_alignment_offset_slicing_and_safe_drop_order() {
        // 16 KiB Apple Silicon & 4 KiB Linux page alignment rounding edge cases.
        assert_eq!(aligned_mapping_len(0, 16384), None);
        assert_eq!(aligned_mapping_len(1, 0), None);
        assert_eq!(aligned_mapping_len(1, 16384), Some(16384));
        assert_eq!(aligned_mapping_len(16384, 16384), Some(16384));
        assert_eq!(aligned_mapping_len(16385, 16384), Some(32768));
        assert_eq!(aligned_mapping_len(4097, 4096), Some(8192));

        #[cfg(unix)]
        {
            use std::io::Write;
            let page = host_page_size().expect("host page size");
            // Non-page-aligned file size spanning more than one host page.
            let file_size = page + 4096 + 123;
            let offset_a: u64 = 64;
            let offset_b: u64 = page as u64 + 32;
            let payload_a: [f32; 4] = [1.25, -2.5, 3.75, 4.0];
            let payload_b: [f32; 4] = [10.5, 20.25, -30.0, 40.75];

            let mut bytes = vec![0u8; file_size];
            for (i, v) in payload_a.iter().enumerate() {
                let at = offset_a as usize + i * 4;
                bytes[at..at + 4].copy_from_slice(&v.to_le_bytes());
            }
            for (i, v) in payload_b.iter().enumerate() {
                let at = offset_b as usize + i * 4;
                bytes[at..at + 4].copy_from_slice(&v.to_le_bytes());
            }

            let path = std::env::temp_dir().join(format!(
                "magnitude-whole-file-mmap-test-{}.bin",
                std::process::id()
            ));
            {
                let mut f = std::fs::File::create(&path).expect("create temp file");
                f.write_all(&bytes).expect("write temp file");
                f.sync_all().expect("sync temp file");
            }
            let open_file = seismic_io::OpenFile::open(&path).expect("open temp file");
            let mapped = Arc::new(
                MappedFile::open(open_file.file(), open_file.size()).expect("mmap file"),
            );
            assert_eq!(mapped.len % page, 0);
            assert!(mapped.len >= file_size);
            let weak = Arc::downgrade(&mapped);

            let catalog = seismic::Devices::discover(&[]).expect("discover devices");
            // Prefer Metal on Apple Silicon so this exercises `newBufferWithBytesNoCopy`;
            // fall back to CPU where Metal is unavailable.
            let device = crate::test_support::open_backend(&catalog, seismic::BackendName::Metal)
                .or_else(|_| crate::test_support::open_backend(&catalog, seismic::BackendName::Cpu))
                .expect("open Metal or CPU device");

            let host_region = unsafe {
                seismic::HostRegion::new(mapped.pointer, mapped.len, mapped.clone())
            };
            let region = seismic::ReadOnlyMappedRegion::new(&device, host_region)
                .expect("wrap read-only whole-file mapping");
            // Drop our direct Arc<MappedFile>; the device region must keep it alive.
            drop(mapped);
            assert!(
                weak.upgrade().is_some(),
                "ReadOnlyMappedRegion must retain MappedFile owner"
            );

            // Unaligned offset (65 % 4 != 0 for F32) is rejected cleanly.
            assert!(!seismic::ReadOnlyMappedRegion::keeps_alignment(
                Element::f32(),
                &[4],
                65
            )
            .unwrap());
            assert!(region.tensor(Element::f32(), &[4], 65).is_err());

            // Aligned slices at non-zero offsets across page boundaries succeed.
            assert!(seismic::ReadOnlyMappedRegion::keeps_alignment(
                Element::f32(),
                &[4],
                offset_a
            )
            .unwrap());
            assert!(seismic::ReadOnlyMappedRegion::keeps_alignment(
                Element::f32(),
                &[4],
                offset_b
            )
            .unwrap());
            let view_a = region
                .tensor(Element::f32(), &[4], offset_a)
                .expect("slice view A");
            let view_b = region
                .tensor(Element::f32(), &[4], offset_b)
                .expect("slice view B");

            // Drop the region handle while sliced Tensor views are still alive:
            // `MappedFile` must remain mapped until the last view drops!
            drop(region);
            assert!(
                weak.upgrade().is_some(),
                "sliced tensor views must keep MappedFile alive after ReadOnlyMappedRegion drops"
            );

            let out_a = view_a.read_to_host().expect("read view A");
            let out_b = view_b.read_to_host().expect("read view B");
            let expected_a: Vec<u8> = payload_a.iter().flat_map(|v| v.to_le_bytes()).collect();
            let expected_b: Vec<u8> = payload_b.iter().flat_map(|v| v.to_le_bytes()).collect();
            assert_eq!(out_a, expected_a);
            assert_eq!(out_b, expected_b);

            drop(view_a);
            assert!(
                weak.upgrade().is_some(),
                "second view still retains MappedFile"
            );
            drop(view_b);
            assert!(
                weak.upgrade().is_none(),
                "MappedFile must be unmapped once the final view drops"
            );

            let _ = std::fs::remove_file(&path);
        }
    }

    #[test]
    fn mincore_warm_vs_cold_reader_policy_selection() {
        use seismic::BackendName;
        use seismic_io::{CachePolicy, CacheResidency, is_warm_cache};

        // Threshold boundary checks (`>= 80%` resident pages, non-empty).
        assert!(!is_warm_cache(0, 0));
        assert!(!is_warm_cache(0, 100));
        assert!(!is_warm_cache(79, 100));
        assert!(is_warm_cache(80, 100));
        assert!(is_warm_cache(100, 100));
        assert!(!is_warm_cache(3, 5));
        assert!(is_warm_cache(4, 5));

        assert_eq!(CachePolicy::for_resident_load(79, 100), CachePolicy::Uncached);
        assert_eq!(CachePolicy::for_resident_load(80, 100), CachePolicy::Cached);

        // `CacheResidency::Unknown` (e.g. Linux non-owned RO file where mincore
        // is untrustworthy) must never be treated as warm.
        assert!(!CacheResidency::Unknown.is_warm());
        assert_eq!(
            CacheResidency::Unknown.resident_load_policy(),
            CachePolicy::Uncached
        );
        let warm = CacheResidency::Known { cached: 80, total: 100 };
        let cold = CacheResidency::Known { cached: 79, total: 100 };

        let max_alloc = 16u64 << 30;
        let file_4g = Some(4u64 << 30);
        let file_24g = Some(24u64 << 30);

        // Warm Metal UMA and host-addressable CPU with eligible mappable
        // tensors within `max_allocation_bytes` -> whole-file mmap (with
        // MADV_SEQUENTIAL + MADV_WILLNEED + MADV_POPULATE_READ on Linux CPU).
        for backend in [BackendName::Metal, BackendName::Cpu] {
            assert_eq!(
                select_file_import_policy(backend, warm, true, file_4g, max_alloc),
                FileImportPolicy::WholeFileMapped
            );
            // With NO eligible mappable tensors -> never allocate an unused
            // mapping; use CachedReader directly.
            assert_eq!(
                select_file_import_policy(backend, warm, false, file_4g, max_alloc),
                FileImportPolicy::CachedReader
            );
            // Exceeding `max_allocation_bytes` -> cached reader fallback.
            assert_eq!(
                select_file_import_policy(backend, warm, true, file_24g, max_alloc),
                FileImportPolicy::CachedReader
            );
        }
        // Discrete GPU backends (CUDA, Vulkan) -> cached reader
        // (`Through::Cache`), bypassing `O_DIRECT`.
        for backend in [BackendName::Cuda, BackendName::Vulkan] {
            assert_eq!(
                select_file_import_policy(backend, warm, true, file_4g, max_alloc),
                FileImportPolicy::CachedReader
            );
        }
        // Cold or `Unknown` residency stays on uncached streaming across every backend.
        for residency in [cold, CacheResidency::Unknown] {
            for backend in [
                BackendName::Metal,
                BackendName::Cuda,
                BackendName::Vulkan,
                BackendName::Cpu,
            ] {
                assert_eq!(
                    select_file_import_policy(backend, residency, true, file_4g, max_alloc),
                    FileImportPolicy::UncachedStreaming
                );
            }
        }

        #[cfg(unix)]
        {
            use std::io::{Read, Seek, SeekFrom, Write};
            let page = host_page_size().expect("host page size");
            let path = std::env::temp_dir().join(format!(
                "magnitude-mincore-warm-policy-test-{}.bin",
                std::process::id()
            ));
            let data = vec![0x5Au8; page * 8];
            {
                let mut f = std::fs::File::create(&path).expect("create temp file");
                f.write_all(&data).expect("write temp file");
                f.sync_all().expect("sync temp file");
            }
            // Read the file sequentially to fault all pages into the OS page cache.
            {
                let mut f = std::fs::File::open(&path).expect("open temp file");
                let mut sink = Vec::new();
                f.read_to_end(&mut sink).expect("read temp file");
                assert_eq!(sink.len(), data.len());
            }
            let open_file = seismic_io::OpenFile::open(&path).expect("OpenFile::open");
            let (cached, total) = open_file
                .cached_pages(0, open_file.size())
                .expect("cached_pages");
            assert_eq!(total, 8);
            assert!(
                open_file.is_warm().expect("is_warm"),
                "recently read file should be warm in OS page cache ({cached}/{total})"
            );
            // After explicit cache eviction, `mincore` reports cold (< 80%).
            let reader = seismic_io::Reader::of(&open_file, CachePolicy::Uncached)
                .expect("open uncached reader");
            reader.evict_cached().expect("evict_cached");
            let (cached_after, total_after) = open_file
                .cached_pages(0, open_file.size())
                .expect("cached_pages after evict");
            assert_eq!(total_after, 8);
            assert!(
                !open_file.is_warm().expect("is_warm after evict"),
                "evicted file should be cold ({cached_after}/{total_after})"
            );

            // Range-scoped probing: fault ONLY the first 2 pages back into cache.
            // The whole 8-page shard is still cold (2/8 = 25%), but the requested
            // 2-page resident range is warm (2/2 = 100%)!
            {
                let mut f = std::fs::File::open(&path).expect("open temp file");
                f.seek(SeekFrom::Start(0)).expect("seek");
                let mut prefix = vec![0u8; page * 2];
                f.read_exact(&mut prefix).expect("read first 2 pages");
            }
            let prefix_residency = open_file
                .cache_residency(&[(0, (page * 2) as u64)])
                .expect("range-scoped cache_residency");
            assert!(
                prefix_residency.is_warm(),
                "requested resident range should be warm ({prefix_residency:?})"
            );
            let tail_residency = open_file
                .cache_residency(&[((page * 4) as u64, (page * 4) as u64)])
                .expect("tail cache_residency");
            assert!(
                !tail_residency.is_warm(),
                "untouched tail range should remain cold ({tail_residency:?})"
            );
            let _ = std::fs::remove_file(&path);
        }
    }

    #[cfg(unix)]
    #[test]
    fn optional_file_access_fallbacks_and_staged_neighbor_slice_reader() {
        use seismic::BackendName;
        use seismic_io::CachePolicy;
        use std::io::{Read, Write};

        let page = host_page_size().expect("host page size");
        let path = std::env::temp_dir().join(format!(
            "magnitude-import-access-fallback-test-{}.bin",
            std::process::id()
        ));
        let mut bytes = vec![0u8; page * 2];
        // Write 8 f32 rows (4 cols each -> 8 * 4 * 4 = 128 bytes) at offset 64.
        let offset = 64u64;
        for row in 0..8u32 {
            for col in 0..4u32 {
                let val = (row * 10 + col) as f32;
                let at = offset as usize + ((row * 4 + col) as usize) * 4;
                bytes[at..at + 4].copy_from_slice(&val.to_le_bytes());
            }
        }
        {
            let mut f = std::fs::File::create(&path).expect("create temp file");
            f.write_all(&bytes).expect("write temp file");
            f.sync_all().expect("sync temp file");
        }
        // Warm the file in page cache.
        {
            let mut f = std::fs::File::open(&path).expect("open temp file");
            let mut sink = Vec::new();
            f.read_to_end(&mut sink).expect("read temp file");
        }
        let open_file = seismic_io::OpenFile::open(&path).expect("OpenFile::open");
        let ranges = [(0u64, open_file.size())];
        let max_alloc = 16u64 << 30;

        // 1. Ineligible shard (`has_mappable = false`) on warm Metal must NEVER
        //    call `open_region`; it goes straight to `CachedReader`.
        let file_source_for_modes = Arc::new(FileSource::open(&path).expect("FileSource::open"));
        let mut region_called = false;
        let mode_ineligible = ImportFileAccess::resolve_shard_mode(
            &open_file,
            &ranges,
            false,
            true,
            BackendName::Metal,
            Some(page),
            max_alloc,
            |_, _| {
                region_called = true;
                Err("should not be called".into())
            },
            || crate::mesh::BoundSourceReader::open(file_source_for_modes.clone(), CachePolicy::Cached),
        );
        assert!(!region_called, "ineligible shard must not attempt whole-file mmap");
        assert!(matches!(mode_ineligible, FileImportMode::CachedReader(_)));

        // 2. Failing `open_region` on warm Metal degrades non-fatally to `CachedReader`.
        let mode_region_fail = ImportFileAccess::resolve_shard_mode(
            &open_file,
            &ranges,
            true,
            false,
            BackendName::Metal,
            Some(page),
            max_alloc,
            |_, _| Err("simulated mmap/Metal refusal".into()),
            || crate::mesh::BoundSourceReader::open(file_source_for_modes.clone(), CachePolicy::Cached),
        );
        assert!(matches!(mode_region_fail, FileImportMode::CachedReader(_)));

        // 3. Failing BOTH `open_region` and `open_cached_reader` degrades non-fatally
        //    to `UncachedStreaming`.
        let mode_both_fail = ImportFileAccess::resolve_shard_mode(
            &open_file,
            &ranges,
            true,
            false,
            BackendName::Metal,
            Some(page),
            max_alloc,
            |_, _| Err("simulated mmap failure".into()),
            || Err(seismic_io::Error::Invalid("simulated reader failure".into())),
        );
        assert!(matches!(mode_both_fail, FileImportMode::UncachedStreaming));

        // 4. Successful `WholeFileMapped` with `has_staged = true` also carries a
        //    `staged_reader` so staged neighbors and slices share the cached reader.
        let catalog = seismic::Devices::discover(&[]).expect("discover devices");
        let device = crate::test_support::open_backend(&catalog, BackendName::Metal)
            .or_else(|_| crate::test_support::open_backend(&catalog, BackendName::Cpu))
            .expect("open Metal or CPU device");
        let file_source = Arc::new(FileSource::open(&path).expect("FileSource::open"));
        let mode_with_neighbors = ImportFileAccess::resolve_shard_mode(
            (*file_source).as_ref(),
            &ranges,
            true,
            true,
            BackendName::Metal,
            Some(page),
            max_alloc,
            |file, size| ImportFileAccess::open_whole_file_region(&device, file, size),
            || crate::mesh::BoundSourceReader::open(file_source.clone(), CachePolicy::Cached),
        );
        assert!(
            matches!(
                &mode_with_neighbors,
                FileImportMode::WholeFileMapped {
                    staged_reader: Some(_),
                    ..
                }
            ),
            "expected WholeFileMapped with staged_reader"
        );
        let mut access_modes = HashMap::new();
        access_modes.insert(
            Arc::as_ptr(&file_source),
            FileImportEntry {
                _source: file_source.clone(),
                mode: mode_with_neighbors,
            },
        );
        let file_access = ImportFileAccess {
            modes: access_modes,
        };

        // 5. `slice_stored_upload_bytes_with_readers` resolves the source-keyed
        //    cached reader from `ImportFileAccess` and produces identical bytes
        //    to `slice_stored_upload_bytes`.
        let stored = Stored::dense(StoredTensor {
            source: file_source,
            offset,
            nbytes: 8 * 4 * 4,
            dtype: DType::F32,
            shape: vec![8, 4],
        });
        let slice = crate::mesh::AxisSlice::Rows { start: 2, len: 3 };
        let via_default = crate::mesh::slice_stored_upload_bytes(&stored, &slice)
            .expect("slice via default");
        let via_cached =
            crate::mesh::slice_stored_upload_bytes_with_readers(&stored, &slice, &file_access)
                .expect("slice via source-keyed cached reader");
        assert_eq!(via_cached, via_default);
        assert_eq!(via_cached.len(), 3 * 4 * 4);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn optional_file_access_fallbacks_cross_shard_grid_and_unregistered_source() {
        use crate::mesh::{SourceReaderMap, SourceReaders};
        use magnitude_artifacts::gguf::Encoding;
        use seismic_io::CachePolicy;
        use std::cell::RefCell;

        let dir = std::env::temp_dir().join(format!(
            "magnitude-cross-shard-grid-test-{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let codes_path = dir.join("shard_codes.bin");
        let grid_path = dir.join("shard_grid.bin");

        // 2x4x4 F8E4M3 codes (32 bytes, 1 byte/elem) with [2, 2] F32 scale grid
        // (2 batches * 2 * 2 * 4 = 32 bytes) stored on a DIFFERENT shard file.
        let codes_bytes: Vec<u8> = (0u8..32).map(|i| 0x10u8.wrapping_add(i)).collect();
        let grid_bytes: Vec<u8> = (0u8..32).map(|i| 0xA0u8.wrapping_add(i)).collect();
        std::fs::write(&codes_path, &codes_bytes).expect("write codes shard");
        std::fs::write(&grid_path, &grid_bytes).expect("write grid shard");

        let codes_source = Arc::new(FileSource::open(&codes_path).expect("open codes shard"));
        let grid_source = Arc::new(FileSource::open(&grid_path).expect("open grid shard"));
        let stored = Stored::GgmlBlocks {
            source: codes_source.clone(),
            offset: 0,
            nbytes: codes_bytes.len() as u64,
            shape: vec![2, 4, 4],
            encoding: Encoding::F8E4M3,
            grid: Some(StoredGrid {
                source: grid_source.clone(),
                offset: 0,
                nbytes: grid_bytes.len() as u64,
                grid: Grid {
                    scale: seismic::GridScale::F32,
                    tile: [2, 2],
                },
            }),
            parts: Vec::new(),
        };
        let slice = crate::mesh::AxisSlice::Rows { start: 2, len: 2 };
        let expected = crate::mesh::slice_stored_upload_bytes(&stored, &slice)
            .expect("baseline slice via default FileSource");

        struct TrackingReaders {
            inner: SourceReaderMap,
            lookups: RefCell<Vec<(*const FileSource, bool)>>,
        }
        impl SourceReaders for TrackingReaders {
            fn bound_reader_for(
                &self,
                source: &FileSource,
            ) -> Option<&crate::mesh::BoundSourceReader> {
                let resolved = self.inner.bound_reader_for(source);
                self.lookups
                    .borrow_mut()
                    .push((source as *const FileSource, resolved.is_some()));
                resolved
            }
        }

        // (a) Both shards registered: primary codes resolve codes_source's reader
        //     and companion scale grid resolves grid_source's OWN reader (never
        //     codes_source's reader!).
        let mut both_map = SourceReaderMap::new();
        both_map
            .open(codes_source.clone(), CachePolicy::Cached)
            .expect("open codes cached reader");
        both_map
            .open(grid_source.clone(), CachePolicy::Cached)
            .expect("open grid cached reader");
        let both_tracked = TrackingReaders {
            inner: both_map,
            lookups: RefCell::new(Vec::new()),
        };
        let got_both =
            crate::mesh::slice_stored_upload_bytes_with_readers(&stored, &slice, &both_tracked)
                .expect("slice with both shard readers");
        assert_eq!(got_both, expected);
        assert_eq!(
            *both_tracked.lookups.borrow(),
            vec![
                (Arc::as_ptr(&codes_source), true),
                (Arc::as_ptr(&grid_source), true),
            ],
            "each shard must resolve its own registered reader"
        );

        // (c) Misbehaving `SourceReaders` returning `grid_source`'s bound reader
        //     when asked for `codes_source`: `resolve_reader_for` rejects the
        //     mismatched `BoundSourceReader` by construction, so `codes_source`
        //     never reads `grid_source`'s bytes.
        struct SwappedReaders(crate::mesh::BoundSourceReader);
        impl SourceReaders for SwappedReaders {
            fn bound_reader_for(
                &self,
                _source: &FileSource,
            ) -> Option<&crate::mesh::BoundSourceReader> {
                Some(&self.0)
            }
        }
        let swapped = SwappedReaders(
            crate::mesh::BoundSourceReader::open(grid_source.clone(), CachePolicy::Cached)
                .expect("open grid bound reader"),
        );
        assert!(
            crate::mesh::resolve_reader_for(&swapped, &codes_source).is_none(),
            "BoundSourceReader opened for grid_source must never resolve for codes_source"
        );
        assert!(
            crate::mesh::resolve_reader_for(&swapped, &grid_source).is_some(),
            "BoundSourceReader opened for grid_source must resolve for grid_source"
        );
        let got_swapped =
            crate::mesh::slice_stored_upload_bytes_with_readers(&stored, &slice, &swapped)
                .expect("slice with swapped reader falls back safely to codes_source");
        assert_eq!(got_swapped, expected);

        // (b) Only primary shard registered: companion grid shard has no
        //     registered reader, resolves `None`, and falls back cleanly to its
        //     own default `FileSource::read` (still matching `expected` bytes).
        let mut primary_only_map = SourceReaderMap::new();
        primary_only_map
            .open(codes_source.clone(), CachePolicy::Cached)
            .expect("open codes cached reader");
        let primary_only_tracked = TrackingReaders {
            inner: primary_only_map,
            lookups: RefCell::new(Vec::new()),
        };
        let got_fallback = crate::mesh::slice_stored_upload_bytes_with_readers(
            &stored,
            &slice,
            &primary_only_tracked,
        )
        .expect("slice with unregistered grid fallback");
        assert_eq!(got_fallback, expected);
        assert_eq!(
            *primary_only_tracked.lookups.borrow(),
            vec![
                (Arc::as_ptr(&codes_source), true),
                (Arc::as_ptr(&grid_source), false),
            ],
            "unregistered grid shard must fall back cleanly to its own FileSource"
        );

        let _ = std::fs::remove_file(&codes_path);
        let _ = std::fs::remove_file(&grid_path);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn overlapped_batch_pipeline_never_exceeds_upload_window() {
        // Simulate the exact double-buffered batch scheduling loop from
        // `preload_component` across mixed normal weights, giant weights
        // (> max_window / 2), and zero-copy mapped weights (`staged = 0`).
        let max_window = 100u64;
        let pipeline_target = (max_window / 2).max(1);
        let plan = ImportPlan::new_for_test(max_window);

        // (file_id, staged_bytes, source_bytes)
        let items: Vec<(u8, u64, u64)> = vec![
            (0, 30, 30),
            (0, 20, 20), // batch 0: staged=50
            (0, 25, 25),
            (0, 25, 25), // batch 1: staged=50 (overlaps batch 0: 50+50 <= 100!)
            (0, 90, 90), // giant weight: must drain batch 1 first, then solo staged=90
            (0, 10, 10), // overlaps giant weight: 90+10 <= 100!
            (1, 0, 40),
            (1, 0, 40), // mapped file 1: staged=0, total=80 <= 100 (overlaps!)
            (1, 0, 40), // mapped file 1: staged=0, total=40 <= 100
        ];

        let mut in_flight_staged = 0u64;
        let mut peak_live_staged = 0u64;
        let mut overlapped_batches = 0usize;
        let mut first = 0usize;
        let mut batch_sizes = Vec::new();

        while first < items.len() {
            let first_staged = items[first].1;
            if in_flight_staged > 0 && in_flight_staged + first_staged > max_window {
                in_flight_staged = 0;
            }
            let remaining = max_window.saturating_sub(in_flight_staged);
            let staged_cap = remaining.min(pipeline_target);
            let len = plan
                .batch_within(items[first..].iter().copied(), staged_cap, max_window)
                .unwrap();
            let batch_staged: u64 = items[first..first + len].iter().map(|i| i.1).sum();
            let live_staged = in_flight_staged + batch_staged;
            assert!(
                live_staged <= max_window,
                "live staged {live_staged} exceeded max_window {max_window}"
            );
            peak_live_staged = peak_live_staged.max(live_staged);
            if in_flight_staged > 0 {
                overlapped_batches += 1;
            }
            in_flight_staged = batch_staged;
            batch_sizes.push(len);
            first += len;
        }

        assert_eq!(batch_sizes, vec![2, 2, 1, 1, 2, 1]);
        assert_eq!(peak_live_staged, 100);
        assert!(
            overlapped_batches >= 2,
            "expected multiple overlapped batches, got {overlapped_batches}"
        );
    }
}
