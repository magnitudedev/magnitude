use super::{
    ArtifactComponent, ArtifactComponentKind, ComponentSelection, FeedForwardProgramSlot,
    ProgramPlan,
};
use crate::error::PlanError;
use crate::memory::ClaimDemand;
use crate::streamed_table::STREAMED_TABLE_ROWS;
use crate::{ExecutionPath, operators};
use magnitude_artifacts::{
    ArtifactIdentity, PackageHeaders, PackageIdentity, PackageManifest,
    gguf::{Encoding, TensorDescriptor},
};
use magnitude_family_contracts::{
    ActivationDType, BlockElement, BlockScale, HeadComponent, HeadHistory, ImportTransform,
    LinearPart, ModelDefinition, ProgressiveCodeDepth, ProgressivePlane, RowRounding, ScaleCodes,
    ScaledActivations, VisionDescription, VisionWeight, WeightDescriptor, WeightKind, WeightRole,
    WeightScope,
};
use magnitude_state::KvCodec;
use crate::operators::{code, scalar};
use crate::programs::graph::GraphError;
use crate::programs::graph::facts::{Numbers, constant};
use seismic::{Argument, BackendName, DType, Dim, Element, GgufScales, Grid, Layout, MetalPacking, OperandRecipe};
use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, Hasher};

#[derive(Clone, Copy, Default)]
struct FxHasher {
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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct FxBuildHasher;

impl BuildHasher for FxBuildHasher {
    type Hasher = FxHasher;

    #[inline]
    fn build_hasher(&self) -> FxHasher {
        FxHasher::default()
    }
}

type FxHashMap<K, V> = HashMap<K, V, FxBuildHasher>;
type FxHashSet<T> = HashSet<T, FxBuildHasher>;

#[inline]
fn fx_map<K, V>() -> FxHashMap<K, V> {
    HashMap::with_hasher(FxBuildHasher)
}

#[inline]
fn fx_map_with_capacity<K, V>(capacity: usize) -> FxHashMap<K, V> {
    HashMap::with_capacity_and_hasher(capacity, FxBuildHasher)
}

#[inline]
fn fx_set<T>() -> FxHashSet<T> {
    HashSet::with_hasher(FxBuildHasher)
}

#[inline]
fn fx_set_with_capacity<T>(capacity: usize) -> FxHashSet<T> {
    HashSet::with_capacity_and_hasher(capacity, FxBuildHasher)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightPlan {
    pub role: WeightRole,
    pub component: ArtifactComponent,
    /// The stored representation of the artifact tensor.
    pub source: Element,
    /// The representation the importer uploads: `source`, or F32 for a
    /// packed weight the host dequantizes exactly (`import_transforms::
    /// dequantize`) because its kernels read dense weights only.
    pub upload: Element,
    pub resident: Element,
    pub shape: Vec<u64>,
    pub descriptor: WeightDescriptor,
    /// Startup upload charge: the logical shape in `upload`.
    pub source_bytes: u64,
    /// The resident representation's bytes, without `scale`.
    pub resident_bytes: u64,
    /// The weight's resident second-level scale (`ImportTransform::
    /// ScaleByTensor`), when it has one.
    pub scale: Option<WeightScalePlan>,
    /// The extent of the weight's resident packing bound (`packing_bound`):
    /// one F32 value per run of its columns, or 0 without one.
    pub bound: u64,
    /// How the load holds the weight's values.
    pub holding: Holding,
    /// Physical axis slice held on this rank (`AxisSlice::Full` for `P == 1`
    /// and replicated weights).
    pub slice: crate::mesh::AxisSlice,
}

/// How a load holds a planned weight's values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Holding {
    /// Every value, imported at load.
    Whole,
    /// A gathered table streamed by rows (`device_table`, `stored_table`):
    /// `shape` is its slots', which hold only some of the table's rows.
    Streamed(StreamedRows),
    /// A routed expert stack streamed through the load's expert bank
    /// (`ExpertBankPlan`), bank group `group`: `shape` is the group's
    /// `[records, N, K]`, which every member layer's entries address, and
    /// `resident_bytes` charges the layer's own records. Its values are the
    /// bank's (empty, or imported whole into its records when it holds
    /// every expert), and it holds its `scale` per expert.
    Banked { group: usize },
}

/// A load's weights as their files store them, split by where it holds them
/// as it runs, so the four sum to the model's stored weights: `held` in the
/// serving device's memory, `host` the routed experts only its host tier
/// holds in host RAM, `streamed` the routed experts neither holds, read from
/// the model file as steps miss them, and `tables` the rows of its tables read
/// by row ([`ModelLoadPlan::unheld_table_bytes`]) that no slot holds, which
/// steps look up a few rows at a time wherever the OS keeps the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WeightPlacement {
    pub held: u64,
    pub host: u64,
    pub streamed: u64,
    pub tables: u64,
}

/// The rows of a streamed gathered table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StreamedRows {
    /// The rows of the stored table.
    pub table_rows: u64,
    /// The rows one step may bring: the rows of the device staging its
    /// tiles pass through, as stored. 0 of a table whose rows the host
    /// writes into their slots (`TableFill::Stored`).
    pub staging_rows: u64,
    /// The landing slots, the last rows of `shape`'s slots: where a read of
    /// rows the device selects finds each row it names that the other slots
    /// do not hold, landed by the host as stored (`landing_bytes`) and
    /// converted ahead of the read. The most rows one such read of the load
    /// names (`selected_read_rows`); 0 of a load without
    /// one, and of a stored table, whose filler writes every row a read
    /// names into its slots.
    pub landing_rows: u64,
    /// How readers find a row's slot.
    pub directory: DirectoryForm,
    pub fill: TableFill,
}

/// The launches a streamed table's stagings serve: the lanes whose launches
/// may name its rows, at the load's depth.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TableFlights {
    pub flights: super::FlightDepth,
    pub lanes: usize,
    /// Whether the load fronts (`ModelLoadPlan::fronts`): its closing prompt
    /// chunk runs its front head launch beside its drafter entry, one
    /// launch beyond the lanes' own.
    pub fronts: bool,
}

impl TableFlights {
    /// A launch brings a table's absent tiles at most twice: as the host
    /// builds it (`ResidentTable::indices`), and as the host observes its
    /// completion, landing its selected read's tiles in slots of their own
    /// (`SubmittedRead::complete`).
    pub const BRINGS: usize = 2;

    /// The stagings a held class of `places` places has in flight
    /// ([`super::FlightDepth::capacity`]).
    pub fn stagings(self, places: usize) -> usize {
        self.flights.capacity(places, self.lanes, Self::BRINGS) + usize::from(self.fronts) * Self::BRINGS
    }
}

/// How the readers of a streamed table find a row's slot (`gathered_row`):
/// a device directory of `[entries, fields]` I32.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DirectoryForm {
    /// Every table row's slot, or -1: 4 bytes per table row.
    Dense,
    /// (row, slot) buckets, linearly probed, a power of two at least twice
    /// the slots: 8 bytes per bucket, whatever the table's rows.
    Hashed,
}

impl DirectoryForm {
    /// The form of a table of `table_rows` rows in `slots` slots: dense
    /// while the table has no more than 16 times its slots of rows (where a
    /// dense directory costs at most what a hashed one of its slots does,
    /// and is read in one access), else hashed.
    pub fn of(table_rows: u64, slots: u64) -> Self {
        match table_rows <= slots.saturating_mul(16) {
            true => Self::Dense,
            false => Self::Hashed,
        }
    }

    /// Entries (`R`) of the directory of a table of `table_rows` rows in
    /// `slots` slots.
    pub fn entries(self, table_rows: u64, slots: u64) -> u64 {
        match self {
            Self::Dense => table_rows,
            Self::Hashed => slots.saturating_mul(2).max(1).next_power_of_two(),
        }
    }

    /// I32 fields (`F`) of an entry: a dense one's slot, a hashed one's row
    /// and slot.
    pub fn fields(self) -> u64 {
        match self {
            Self::Dense => 1,
            Self::Hashed => 2,
        }
    }
}

/// How a streamed table's rows reach their slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TableFill {
    /// In the table's resident representation, converted by the weight's
    /// import entry from staging, queued ahead of the step that names them;
    /// the stagings serve the load's flights (`TableFlights`).
    Imported(TableFlights),
    /// In the table's resident representation, read from the artifact as
    /// stored and converted row by row by the host (the CPU backend's
    /// registered row conversion), which writes them into slots the device
    /// reads in place (`stored_rows`). A step reading them waits at a gate
    /// until the host has written them.
    Stored,
}

/// The bytes of the first `leading` of `rows` leading rows of a tensor of
/// `bytes`, which lie first: in proportion. None where there are fewer
/// rows, or the bytes do not divide evenly into them. The one rule of every
/// prefix of an expert stack, planned ([`WeightPlan::leading`]) and stored.
pub(crate) fn leading_bytes(bytes: u64, rows: u64, leading: u64) -> Option<u64> {
    (rows > 0 && leading <= rows && bytes % rows == 0).then(|| bytes / rows * leading)
}

impl WeightPlan {
    /// The plan of this expert stack's first `experts` experts: its shape,
    /// its source and resident bytes, and its second-level scale, of that
    /// many leading rows (one scale per expert, the first `experts` of its
    /// stored values; a single stored one serves any number). None where it
    /// has fewer experts, or its bytes or scales do not divide into its
    /// rows.
    pub fn leading(&self, experts: u64) -> Option<Self> {
        let rows = *self.shape.first()?;
        (experts <= rows).then_some(())?;
        let part = |bytes: u64| leading_bytes(bytes, rows, experts);
        let scale = match &self.scale {
            None => None,
            Some(scale) if scale.row_tensor.is_none() && scale.stored == 1 => {
                let resident_bytes = experts
                    .checked_mul(scale.rows)?
                    .checked_mul(size_of::<f32>() as u64)?;
                Some(WeightScalePlan {
                    extent: experts,
                    resident_bytes,
                    ..scale.clone()
                })
            }
            Some(scale) if scale.extent == rows => Some(WeightScalePlan {
                extent: experts,
                resident_bytes: part(scale.resident_bytes)?,
                ..scale.clone()
            }),
            Some(_) => return None,
        };
        Some(Self {
            shape: [&[experts][..], &self.shape[1..]].concat(),
            source_bytes: part(self.source_bytes)?,
            resident_bytes: part(self.resident_bytes)?,
            scale,
            ..self.clone()
        })
    }

    /// The rows of a gathered table that is streamed; `None` for a weight
    /// held otherwise.
    pub fn streamed(&self) -> Option<StreamedRows> {
        match self.holding {
            Holding::Streamed(streamed) => Some(streamed),
            Holding::Whole | Holding::Banked { .. } => None,
        }
    }

    /// The bank group of a routed expert stack the load streams.
    pub fn banked(&self) -> Option<usize> {
        match self.holding {
            Holding::Banked { group } => Some(group),
            Holding::Whole | Holding::Streamed(_) => None,
        }
    }

    /// Whether the importer uploads host-prepared bytes (transformed or
    /// dequantized) rather than the stored range as is. A second-level
    /// scale leaves the weight's bytes as stored.
    pub fn host_prepared(&self) -> bool {
        self.descriptor.transforms.iter().any(|transform| {
            !matches!(
                transform,
                ImportTransform::ScaleByTensor { .. } | ImportTransform::ScaleByRow { .. }
            )
        }) || self.upload != self.source
    }

    /// Whether the host places the weight's resident bytes itself (a
    /// progressive plane): the device holds them as uploaded, with no import
    /// entry.
    pub fn placed_on_host(&self) -> bool {
        self.progressive_depth().is_some()
    }

    /// Whether the weight is a table whose slots the host fills
    /// (`TableFill::Stored`): it takes no import entry.
    pub fn stored_in_slots(&self) -> bool {
        matches!(
            self.streamed(),
            Some(StreamedRows {
                fill: TableFill::Stored,
                ..
            })
        )
    }

    /// Whether the weight is an imported table whose landing slots hold the
    /// rows a read of rows the device selects names that its other slots do
    /// not (`StreamedRows::landing_rows`).
    pub fn lands_selected_rows(&self) -> bool {
        matches!(
            self.streamed(),
            Some(StreamedRows {
                fill: TableFill::Imported(_),
                landing_rows: 1..,
                ..
            })
        )
    }

    /// The source code depth retained by a progressive placement.
    pub(crate) fn progressive_depth(&self) -> Option<ProgressiveCodeDepth> {
        self.descriptor.progressive().map(|(_, depth)| depth)
    }

    /// The shape of the stored tensor this weight is made of: `shape`, with
    /// a streamed table's rows in place of its slots, and a banked stack's
    /// experts in place of its group's records.
    pub fn stored_shape(&self) -> Vec<u64> {
        match self.holding {
            Holding::Whole => self.shape.clone(),
            Holding::Streamed(streamed) => self.table_rows_shape(streamed.table_rows),
            Holding::Banked { .. } => self.descriptor.shape.clone(),
        }
    }

    /// The shape `[R, F]` of a streamed table's device directory
    /// (`DirectoryForm`); `[0, 1]`, the empty directory, of a weight held
    /// whole.
    pub fn directory_shape(&self) -> [u64; 2] {
        self.streamed().map_or([0, 1], |streamed| {
            [
                streamed
                    .directory
                    .entries(streamed.table_rows, self.table_slots()),
                streamed.directory.fields(),
            ]
        })
    }

    /// A streamed table's slots: the rows of `shape` (a stored table's
    /// records of rows, `[records, rows, width]`).
    pub fn table_slots(&self) -> u64 {
        self.shape[..self.shape.len() - 1].iter().product()
    }

    /// The stored bytes of a streamed table's rows its slots do not hold
    /// (its landing slots hold a read's rows only until it converts them),
    /// each as the model file stores it: what its steps read from the file.
    /// None of a weight held otherwise.
    pub fn unheld_bytes(&self) -> Result<u64, String> {
        let Some(streamed) = self.streamed() else {
            return Ok(0);
        };
        let held = self.table_slots().saturating_sub(streamed.landing_rows).min(streamed.table_rows);
        representation_bytes(self.source, &[1, self.table_width()])?
            .checked_mul(streamed.table_rows - held)
            .ok_or_else(|| "unheld table bytes overflow".to_owned())
    }

    /// The width of a streamed table's rows.
    pub fn table_width(&self) -> u64 {
        self.shape[self.shape.len() - 1]
    }

    /// `rows` rows of a streamed table, `[rows, width]`.
    fn table_rows_shape(&self, rows: u64) -> Vec<u64> {
        vec![rows, self.table_width()]
    }

    /// The allocations a streamed table holds beside its slots: the
    /// directory, the staging its tiles pass through and the landing staging
    /// its landing slots are converted from, both as stored, and the notice a
    /// selected read's step copies its `[rows, 2]` selection into. Zeros for
    /// a weight held whole.
    pub fn streamed_bytes(&self) -> Result<[u64; 4], String> {
        let Some(streamed) = self.streamed() else {
            return Ok([0; 4]);
        };
        let rows = |rows| self.table_rows_shape(rows);
        Ok([
            representation_bytes(Element::i32(), &self.directory_shape())?,
            self.staging_bytes(1)?,
            representation_bytes(self.upload, &rows(streamed.landing_rows))?,
            representation_bytes(Element::i32(), &[streamed.landing_rows, 2])?,
        ])
    }

    /// The stagings a streamed table's tiles pass through, as stored, that a
    /// held class of `places` places has in flight (`TableFlights::stagings`,
    /// `DeviceTable::hold_places`); none of a weight held whole or a stored
    /// table.
    pub fn staging_bytes(&self, places: usize) -> Result<u64, String> {
        let Some(StreamedRows { fill: TableFill::Imported(flights), staging_rows, .. }) = self.streamed() else {
            return Ok(0);
        };
        representation_bytes(self.upload, &self.table_rows_shape(staging_rows))?
            .checked_mul(flights.stagings(places) as u64)
            .ok_or_else(|| "a streamed table's stagings overflow".to_owned())
    }

    /// Every resident byte of the weight: its representation, its scale, its
    /// packing bound and what a streamed table holds beside its slots.
    pub fn storage_bytes(&self) -> Result<u64, String> {
        let overflow = || "resident weight byte count overflows".to_owned();
        let scale = self.scale.as_ref().map_or(0, |scale| scale.resident_bytes);
        let bound = self.bound.checked_mul(4).ok_or_else(overflow)?;
        [scale, bound]
            .into_iter()
            .chain(self.streamed_bytes()?)
            .try_fold(self.resident_bytes, u64::checked_add)
            .ok_or_else(overflow)
    }

    /// Total stored weight bytes of this weight's extent on disk/artifact,
    /// including the full routed expert stack for `Holding::Banked` weights
    /// whose `resident_bytes` are owned by `ExpertBank` rather than `WeightPlan`.
    pub fn stored_extent_bytes(&self) -> Result<u64, String> {
        match self.holding {
            Holding::Whole => representation_bytes(self.source, &self.shape),
            Holding::Streamed(streamed) => {
                representation_bytes(self.source, &[streamed.table_rows, self.table_width()])
            }
            Holding::Banked { .. } => representation_bytes(self.source, &self.descriptor.shape),
        }
    }

    /// The entries of the record table the weight's storage holds where its
    /// import entry writes it through a record port
    /// (`ModelLoadPlan::with_record_ports`): a weight imported whole binds
    /// its import view's matrices (`native_import::import_view`), and a
    /// streamed imported table's slots hold the table of their tiles, into
    /// which every run and landed read binds (`DeviceTable::new`); a stored
    /// table's slots, which `stored_rows` reads through a record port, hold
    /// the table of their records (`StoredTable::new`). None of a weight no
    /// entry imports: a banked stack (its records are the bank's) and a
    /// plane the host places.
    pub fn record_table_entries(&self) -> Result<u64, String> {
        match self.holding {
            Holding::Banked { .. } => Ok(0),
            Holding::Streamed(StreamedRows {
                fill: TableFill::Stored,
                ..
            }) => Ok(self.shape[0]),
            Holding::Streamed(_) => Ok(self.shape[0] / self.resident.tile_rows()),
            Holding::Whole if self.placed_on_host() => Ok(0),
            Holding::Whole => crate::programs::native_import::import_view(&self.shape)
                .map(|[matrices, ..]| matrices)
                .map_err(|error| error.to_string()),
        }
    }

    /// The extent of the weight's accumulator-scale port: 0 without a
    /// second-level scale, else its resident scale's (1 for a per-tensor
    /// matrix scale, `N` for a per-row matrix scale, or `E` for a stacked
    /// weight's matrix count).
    pub fn scale_extent(&self) -> u64 {
        self.scale.as_ref().map_or(0, WeightScalePlan::port_extent)
    }

    /// The per-matrix row extent of the weight's accumulator-scale port:
    /// `0` without a scale, `1` for per-matrix scale only, `N` for per-row
    /// scale.
    pub fn scale_rows(&self) -> u64 {
        self.scale.as_ref().map_or(0, |scale| scale.rows)
    }
}

/// A resident weight's token packing: a weight in the layout the
/// token-packing projection forms read (Metal's `rows32`) that the form
/// admits (`Element::metal_packing`); `None` for any other.
fn packing(resident: Element) -> Option<MetalPacking> {
    (resident.layout() == Layout::Rows32)
        .then(|| resident.metal_packing())
        .flatten()
}

/// The columns of one run of a resident weight's packing bound, the columns
/// that share a scale, for a weight with a token packing; `None` for any
/// other.
pub fn packing_run(resident: Element) -> Option<u64> {
    packing(resident).map(|packing| u64::from(packing.run()))
}

/// The extent of a weight's packing bound (the `packing_bound` entry), the
/// runs of its K columns for a matrix with a packing run, else 0. Per run it
/// holds the largest squared l2 norm of a row's codes minus their centre
/// over the matrix's rows, made with the weight on the device when it is
/// imported: the packed projection forms
/// (`kernels/metal/lib/projection/packing.h`) certify their activation gains
/// against it rather than against every row of the format.
fn packing_bound(resident: Element, logical: &[u64]) -> u64 {
    match (logical, packing_run(resident)) {
        ([_, columns], Some(run)) if columns % run == 0 => columns / run,
        _ => 0,
    }
}

/// A packed weight's second-level epilogue scale (`<stem>.scale` F32 `[1]`/`[E]`
/// and/or `<stem>.row_scale` F16 `[N]`/`[E, N]`): resident beside the weight as
/// F32 (`tscale * f32(row_scale)` fused at import time so FP16 cannot overflow
/// or underflow). Entries multiply their F32 accumulator by it strictly in the
/// epilogue (zero inner K-loop cost); an entry without a scale port refuses the
/// weight at plan time.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct WeightScalePlan {
    /// Stored per-tensor / per-matrix F32 scale (`<stem>.scale`), when present.
    pub tensor: Option<String>,
    /// Stored matrix extent of `tensor`: 1, or the weight's matrix count (0 when absent).
    pub stored: u64,
    /// Stored per-row F16 scale (`<stem>.row_scale`), when present.
    pub row_tensor: Option<String>,
    /// Stored full row count of `row_tensor` before any row slice (0 when absent).
    pub stored_rows: u64,
    /// Row slice offset from `ImportTransform::Rows` (0 for unsliced weights).
    pub row_offset: u64,
    /// Periodic row permutation from `ImportTransform::PermuteRows` (empty when
    /// unpermuted), mapping logical row `g * P + i` to stored row `g * P + order[i]`.
    pub row_permutation: Vec<u64>,
    /// Whether this weight is a 3D expert stack (`true`) or 2D matrix (`false`).
    pub stacked: bool,
    /// Whether a per-expert scalar scale on `ExpertDown` is folded into router
    /// combine weights (`true`, 1D `[E]`) rather than applied in the `down`
    /// epilogue (`false`, 2D `[E, R]`).
    pub folded_per_expert: bool,
    /// Resident matrix extent: 1 for a matrix, the matrix count for a stacked
    /// weight (a stored `[1]` is repeated per matrix).
    pub extent: u64,
    /// Resident per-matrix row extent: `1` for per-matrix scale only, `N` for
    /// per-row scale.
    pub rows: u64,
    /// `extent * rows` F32 values (`extent * rows * 4` bytes).
    pub resident_bytes: u64,
}

impl WeightScalePlan {
    /// True iff this scale varies per output row (`<stem>.row_scale` present).
    pub const fn is_per_row(&self) -> bool {
        self.row_tensor.is_some()
    }

    /// The resident device tensor shape uploaded by `residency::import_scale_sliced`
    /// and declared on `WeightPart::Scale` graph ports.
    pub fn resident_shape(&self) -> Vec<u64> {
        if self.stacked {
            if self.folded_per_expert {
                vec![self.extent]
            } else {
                vec![self.extent, self.rows]
            }
        } else if self.is_per_row() {
            vec![self.rows]
        } else {
            vec![self.extent]
        }
    }

    /// Scalar port extent `S` used by dense (`1` or `N`) and routed (`E`)
    /// binding descriptors.
    pub const fn port_extent(&self) -> u64 {
        if self.stacked {
            self.extent
        } else if self.is_per_row() {
            self.rows
        } else {
            self.extent
        }
    }
}

/// A projection weight's planned form at an entry with an accumulator-scale
/// port: its resident element and scale extents (`0` without a scale).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ScalableWeight {
    pub element: Element,
    /// For dense weights: `0` (none), `1` (per-tensor), or `N` (per-row).
    /// For stacked expert weights: `0` (none) or `E` (experts).
    pub scale: u64,
    /// Per-matrix row scale extent: `0` (none), `1` (per-matrix), or `N` (per-row).
    pub scale_rows: u64,
}

/// Physical resident storage identity. Multiple semantic roles may name one
/// tensor, while distinct resident representations, distinct import transforms,
/// and distinct axis slices of one stored tensor require distinct storage.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct WeightStorageIdentity {
    pub component: ArtifactComponent,
    pub tensor_name: String,
    pub transforms: Vec<ImportTransform>,
    pub resident: Element,
    pub slice: crate::mesh::AxisSlice,
}

impl WeightPlan {
    pub fn storage_identity(&self) -> WeightStorageIdentity {
        WeightStorageIdentity {
            component: self.component,
            tensor_name: self.descriptor.name.clone(),
            transforms: self.descriptor.transforms.clone(),
            resident: self.resident,
            slice: self.slice.clone(),
        }
    }

    /// Derive a sliced [`WeightPlan`] for one rank, validating alignment
    /// (`Rows`, `Cols`, `MultiRows`, forbidding K-slicing progressive output
    /// planes), updating `shape`, recomputing `source_bytes`, `resident_bytes`,
    /// and per-shard `bound`, and replicating any second-level `scale` (NVFP4).
    pub fn sliced(
        &self,
        slice: crate::mesh::AxisSlice,
        encoding: Encoding,
        grid: Option<Grid>,
    ) -> Result<Self, PlanError> {
        if slice.is_full() {
            return Ok(self.clone());
        }
        let sliced_shape = crate::mesh::validate_slice(
            self.role.kind,
            encoding,
            grid,
            &self.shape,
            &slice,
        )
        .map_err(PlanError::ResourcePlanning)?;
        let source_bytes = representation_bytes(self.upload, &sliced_shape)
            .map_err(|e| PlanError::ResourcePlanning(e.to_string()))?;
        let resident_bytes = representation_bytes(self.resident, &sliced_shape)
            .map_err(|e| PlanError::ResourcePlanning(e.to_string()))?;
        let bound = if self.bound > 0 {
            packing_bound(self.resident, &sliced_shape)
        } else {
            0
        };
        let mut out = self.clone();
        out.shape = sliced_shape;
        out.source_bytes = source_bytes;
        out.resident_bytes = resident_bytes;
        // Per-expert second-level scales (`ExpertGate` / `ExpertUp`, plus
        // per-row `ExpertDown`) narrow along axis 0 under `AxisSlice::Leading`
        // to match physically sliced `[local_e, N, K]` stacks. Per-expert
        // scalar `ExpertDown` (`folded_per_expert`) is folded at router
        // selection before E-split route filtering, so it remains replicated
        // across `[global_E]` on every rank. Per-row scales also narrow along
        // their row axis under `Rows` / `MultiRows` (TP N-split).
        if let Some(ref mut scale) = out.scale {
            match &slice {
                crate::mesh::AxisSlice::Leading { len, .. } if !scale.folded_per_expert => {
                    if self.shape.first().copied() == Some(scale.extent) {
                        scale.extent = *len;
                        scale.resident_bytes = scale
                            .extent
                            .checked_mul(scale.rows)
                            .and_then(|elems| elems.checked_mul(size_of::<f32>() as u64))
                            .ok_or_else(|| {
                                PlanError::ResourcePlanning("scale resident_bytes overflow".into())
                            })?;
                    }
                }
                crate::mesh::AxisSlice::Rows { len, .. } if scale.is_per_row() => {
                    scale.rows = *len;
                    scale.resident_bytes = scale
                        .extent
                        .checked_mul(scale.rows)
                        .and_then(|elems| elems.checked_mul(size_of::<f32>() as u64))
                        .ok_or_else(|| {
                            PlanError::ResourcePlanning("scale resident_bytes overflow".into())
                        })?;
                }
                crate::mesh::AxisSlice::MultiRows(ranges) if scale.is_per_row() => {
                    let total: u64 = ranges.iter().map(|(_, l)| *l).sum();
                    scale.rows = total;
                    scale.resident_bytes = scale
                        .extent
                        .checked_mul(scale.rows)
                        .and_then(|elems| elems.checked_mul(size_of::<f32>() as u64))
                        .ok_or_else(|| {
                            PlanError::ResourcePlanning("scale resident_bytes overflow".into())
                        })?;
                }
                _ => {}
            }
        }
        out.bound = bound;
        out.slice = slice;
        Ok(out)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct EmbeddingBinding {
    pub table: Element,
    pub activation: Element,
    /// Resident second-level scale form (`0` = none, `1` = per-tensor, `2` = per-row).
    pub table_scale: u8,
    /// Static inverse basis mode fused into `embedding_rows`
    /// (`0` = none, `1` = inverse universal fixed `RHT256`, `2` = self-inverse `WHT256`).
    pub rht_mode: u8,
}

impl EmbeddingBinding {
    /// Static `RHT` mode fused into `embedding_rows` (`0`, `1`, or `2`).
    pub const fn rht_mode(self) -> u64 {
        self.rht_mode as u64
    }
}

/// A rounding as the entries take it (`rounding.seismic`'s four scalars):
/// the one conversion of a [`RowRounding`] to them, for every entry that
/// rounds a row. A graph holds its scalars as numbers
/// ([`RoundingArgs::words`]) and its floor, held as its bits, as a real.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RoundingArgs {
    pub block: i32,
    pub element: i32,
    pub scale: i32,
    amax_floor_bits: u32,
}

impl RoundingArgs {
    /// No rounding: `block` 0.
    pub const NONE: Self = Self { block: 0, element: 0, scale: 0, amax_floor_bits: 0 };

    /// Whether it rounds anything (`block` > 0).
    pub fn rounds(self) -> bool {
        self.block > 0
    }

    pub fn amax_floor(self) -> f32 {
        f32::from_bits(self.amax_floor_bits)
    }

    /// A graph's part of it: its integer scalars as numbers and its floor
    /// as a real, which reach only its entries' arguments; none where it
    /// rounds nothing.
    pub(crate) fn part(self) -> Option<(RoundingWords<u64>, f64)> {
        self.rounds().then(|| {
            (
                RoundingWords { block: code(self.block), element: code(self.element), scale: code(self.scale) },
                f64::from(self.amax_floor()),
            )
        })
    }

    /// Whether the Metal and CUDA entries can round a `width`-value row
    /// with it (`round_lanes`): they spread the row over 32 lanes of
    /// `width / 32` values, and a run lies within one lane or spans a power
    /// of two of aligned lanes, so `width / block` is a multiple of 32 or a
    /// power of two. Contract validation holds `block` to dividing `width`.
    pub fn rounds_in_lanes(self, width: u64) -> bool {
        if !self.rounds() {
            return true;
        }
        let block = u64::try_from(self.block).expect("a rounding's positive run");
        assert!(
            width.is_multiple_of(block),
            "a validated rounding's run of {block} divides its row's width {width}"
        );
        // A row spreads over 32 lanes of width / 32 values each; a run
        // stays within a lane or spans a power of two of whole lanes.
        let runs = width / block;
        width.is_multiple_of(32) && (runs.is_multiple_of(32) || runs.is_power_of_two())
    }
}

/// A rounding's integer scalars (`block`, `element`, `scale`) as numbers of
/// a graph; its floor is a real ([`RoundingArgs::part`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct RoundingWords<D = Dim> {
    pub block: D,
    pub element: D,
    pub scale: D,
}

impl<D> Numbers<D> for RoundingWords<D> {
    type Of<E> = RoundingWords<E>;
    fn map<E>(self, f: &mut impl FnMut(D) -> E) -> RoundingWords<E> {
        RoundingWords { block: f(self.block), element: f(self.element), scale: f(self.scale) }
    }
}

/// A rounding as an entry's four scalar arguments.
#[derive(Clone, Copy)]
pub(crate) struct RoundingArguments {
    pub block: Argument<i32>,
    pub element: Argument<i32>,
    pub scale: Argument<i32>,
    pub amax_floor: Argument<f32>,
}

impl RoundingArguments {
    /// The arguments of a graph's rounding part ([`RoundingArgs::part`]):
    /// every scalar 0 where it has none.
    pub(crate) fn of(part: Option<(&RoundingWords, &Argument<f64>)>) -> Result<Self, GraphError> {
        Ok(match part {
            Some((words, amax_floor)) => Self {
                block: scalar(&words.block, "a rounding's run")?,
                element: scalar(&words.element, "a rounding's element code")?,
                scale: scalar(&words.scale, "a rounding's scale code")?,
                amax_floor: amax_floor.f32(),
            },
            None => Self { block: 0.into(), element: 0.into(), scale: 0.into(), amax_floor: 0.0.into() },
        })
    }
}

/// `rounding` as the entries' scalars: `block` 0 for none. Contract
/// validation bounds the run and the floor; a run past `i32` is an invariant
/// violation.
pub fn rounding_args(rounding: RowRounding) -> RoundingArgs {
    match rounding {
        RowRounding::None => RoundingArgs::NONE,
        RowRounding::Block(block) => RoundingArgs {
            block: i32::try_from(block.block).expect("a validated rounding run fits i32"),
            amax_floor_bits: {
                assert!((block.amax_floor as f32).is_normal(), "a validated rounding's floor is a positive normal f32");
                (block.amax_floor as f32).to_bits()
            },
            element: match block.element {
                BlockElement::E4M3 => 0,
                BlockElement::E2M1 => 1,
            },
            scale: match block.scale {
                BlockScale::Ue8m0 => 0,
                BlockScale::E4M3 => 1,
            },
        },
    }
}

/// The static axes the attention entries are specialized to: its
/// structure and its numbers. Optional parts of the operator are axes of
/// extent 0 or 1 (`attention.seismic`), which its [`AttentionForm`]
/// decides.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AttentionShape<T = (), A = ()> {
    pub form: AttentionForm<T, A>,
    pub widths: AttentionWidths<u64>,
    /// The layer's trained key rounding (`ProjectedRows::rounding`), applied
    /// to each prepared key before it is attended and stored: the dense
    /// entries' `KR` ([`Self::rounds_keys`]) and their four `key_*`
    /// scalars.
    pub key_rounding: RoundingArgs,
}

impl<T, A> AttentionShape<T, A> {
    /// Drop the form's payloads, keeping only its structural axes and widths.
    pub fn unit(&self) -> AttentionShape {
        AttentionShape {
            form: self.form.unit(),
            widths: self.widths,
            key_rounding: self.key_rounding,
        }
    }

    /// Its numbers as constant dimensions: what every arithmetic of it below
    /// is computed from ([`AttentionWidths`]).
    fn dims(&self) -> AttentionWidths<Dim> {
        constant(self.widths)
    }

    pub fn heads(&self) -> u64 {
        self.dims().heads().fixed()
    }

    /// `KR` ∈ {0, 1}: whether the dense entries round each prepared key.
    pub fn rounds_keys(&self) -> u64 {
        u64::from(self.key_rounding.rounds())
    }

    /// `I` ∈ {0, W}: gate columns after each query head's W columns.
    pub fn interleaved_gate(&self) -> u64 {
        self.dims().interleaved_gate(&self.form).fixed()
    }

    /// `U` ∈ {0, 1, W}: separate gate values per query head.
    pub fn separate_gate(&self) -> u64 {
        self.dims().separate_gate(&self.form).fixed()
    }

    /// Whether the shape takes a form beyond the base dense mix every
    /// backend's decode entry is held to: a query norm apart from the key's,
    /// stored-key values, adjacent or trailing pairs, the output rotary,
    /// rounded keys or picks. Only such a shape's decode classes may attend
    /// with the prefill entry (`operators::attention::graph::dense_decodes`).
    pub fn extends_base_form(&self) -> bool {
        let form = &self.form;
        form.query_norm != form.key_norm
            || form.stored_key()
            || form.is_absorbed()
            || form.rotary_adjacent
            || form.rotary_trailing
            || form.output_rotary
            || self.key_rounding.rounds()
            || self.widths.picks != 0
    }

    /// `Q`: query (and interleaved gate) projection rows.
    pub fn query_rows(&self) -> u64 {
        self.dims().query_rows(&self.form).fixed()
    }

    /// `GR`: separate gate projection rows.
    pub fn gate_rows(&self) -> u64 {
        self.dims().gate_rows(&self.form).fixed()
    }

    /// `K`: key projection rows.
    pub fn key_rows(&self) -> u64 {
        self.dims().key_rows(&self.form).fixed()
    }

    /// `V`: value projection rows.
    pub fn value_rows(&self) -> u64 {
        self.dims().value_rows(&self.form).fixed()
    }

    /// `VK` ∈ {0, 1}: whether the values are the stored keys.
    pub fn stored_key(&self) -> u64 {
        u64::from(self.form.stored_key())
    }

    /// Unrotated columns of a head.
    pub fn static_width(&self) -> u64 {
        self.dims().static_width().fixed()
    }

    /// The projection entry's dimensions at `rows` rows, its query segment
    /// projecting `query_segment` rows (`AttentionBinding::query_segment_rows`).
    pub fn project_dimensions(&self, rows: u64, query_segment: u64) -> [(&'static str, u64); 6] {
        fixed(self.dims().project_dimensions(&self.form, Dim::from(rows), Dim::from(query_segment)))
    }

    /// Projection of history rows has no query or gate outputs.
    pub fn key_value_dimensions(&self, rows: u64) -> [(&'static str, u64); 6] {
        fixed(self.dims().key_value_dimensions(&self.form, Dim::from(rows)))
    }

    /// The static axes of the fused attention entries.
    pub fn mix_statics(&self) -> [(&'static str, u64); 16] {
        fixed(self.dims().mix_statics(&self.form))
    }

    /// The static axes of the dense fused entries: the shared ones, then
    /// the key rounding and the second source's picks, which no K8/V4 entry
    /// holds.
    pub fn dense_mix_statics(&self) -> Vec<(&'static str, u64)> {
        let widths = self.dims();
        self.mix_statics()
            .into_iter()
            .chain(fixed(widths.dense_statics(self.key_rounding.rounds())))
            .collect()
    }

    /// The dense fused entries' dimensions: [`Self::mix_dimensions`], the
    /// key rounding, the picks and the second source's plane rows `TS`.
    pub fn dense_mix_dimensions(
        &self,
        rows: u64,
        history_rows: u64,
        segments: u64,
        selected_rows: u64,
    ) -> Vec<(&'static str, u64)> {
        let widths = self.dims();
        self.mix_dimensions(rows, history_rows, segments)
            .into_iter()
            .chain(fixed(widths.dense_statics(self.key_rounding.rounds())))
            .chain([("TS", selected_rows)])
            .collect()
    }

    /// The fused entries' dimensions for `rows` rows over `history_rows`
    /// history rows read in `segments` visible spans.
    pub fn mix_dimensions(
        &self,
        rows: u64,
        history_rows: u64,
        segments: u64,
    ) -> [(&'static str, u64); 19] {
        fixed(self.dims().mix_dimensions(
            &self.form,
            Dim::from(rows),
            Dim::from(history_rows),
            Dim::from(segments),
        ))
    }
}

impl AttentionShape {
    /// Whether the cache-publishing entries lack the fused entries' axis
    /// `name`.
    pub fn unread_by_appends(name: &str) -> bool {
        matches!(name, "G" | "I" | "U" | "SK" | "NQ" | "RO" | "R" | "KS" | "TS" | "AB")
    }
}

/// Named dimensions of constant [`Dim`]s as their values.
fn fixed<const N: usize>(dimensions: [(&'static str, Dim); N]) -> [(&'static str, u64); N] {
    dimensions.map(|(name, dimension)| (name, dimension.fixed()))
}

/// Where an attention's gate values come from: none, `W` columns after each
/// query head's in its projection (`I = W`), or a separate projection
/// segment ([`SeparateGate`]) carrying `T` (`()` in a shape's form,
/// `Element` in a kernel binding, `PackedWeight` in a graph's weights).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GateSpec<T = ()> {
    None,
    Interleaved,
    Separate(SeparateGate, T),
}

impl<T> GateSpec<T> {
    /// The separate gate's payload, when gated separately.
    pub fn separate(&self) -> Option<&T> {
        match self {
            Self::Separate(_, value) => Some(value),
            Self::None | Self::Interleaved => None,
        }
    }

    /// Drop the payload, keeping only the gate structure.
    pub fn unit(&self) -> GateSpec {
        match self {
            Self::None => GateSpec::None,
            Self::Interleaved => GateSpec::Interleaved,
            Self::Separate(unit, _) => GateSpec::Separate(*unit, ()),
        }
    }

    /// Fallibly map the separate gate's payload.
    pub fn try_map<U, E>(self, f: impl FnOnce(T) -> Result<U, E>) -> Result<GateSpec<U>, E> {
        Ok(match self {
            Self::None => GateSpec::None,
            Self::Interleaved => GateSpec::Interleaved,
            Self::Separate(unit, value) => GateSpec::Separate(unit, f(value)?),
        })
    }
}

/// `U`: a separate gate's values per query head.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SeparateGate {
    /// `U = 1`: one gate value per head.
    Head,
    /// `U = W`: one gate value per column.
    Element,
}

/// Where an attention layer's keys and values come from: shared from an
/// earlier layer (`F = 0`), or freshly projected (`F = 1`) with key `T` and
/// values [`ValueSpec<T>`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KeyValueSpec<T = ()> {
    Shared,
    Fresh {
        key: T,
        value: ValueSpec<T>,
    },
}

/// Where a fresh attention layer's values come from (`ValueSource`),
/// carrying `T` when projected on their own (`V > 0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ValueSpec<T = ()> {
    /// Their own projection (`V` rows).
    Projected(T),
    /// The raw key projection, before key norm and rotary.
    RawKey,
    /// The stored key row (`VK = 1`): the history holds no value plane.
    StoredKey,
}

impl<T> KeyValueSpec<T> {
    /// `F`: whether the layer projects and appends its own keys and values.
    pub fn is_fresh(&self) -> bool {
        matches!(self, Self::Fresh { .. })
    }

    /// The key projection's payload, when fresh.
    pub fn key(&self) -> Option<&T> {
        match self {
            Self::Fresh { key, .. } => Some(key),
            Self::Shared => None,
        }
    }

    /// The value projection's payload, when fresh and projected on its own.
    pub fn value(&self) -> Option<&T> {
        match self {
            Self::Fresh { value: ValueSpec::Projected(value), .. } => Some(value),
            Self::Shared
            | Self::Fresh { value: ValueSpec::RawKey | ValueSpec::StoredKey, .. } => None,
        }
    }

    /// `VK`: whether the values are the stored keys.
    pub fn is_stored_key(&self) -> bool {
        matches!(self, Self::Fresh { value: ValueSpec::StoredKey, .. })
    }

    /// Drop the payloads, keeping only the key/value structure.
    pub fn unit(&self) -> KeyValueSpec {
        match self {
            Self::Shared => KeyValueSpec::Shared,
            Self::Fresh { value, .. } => KeyValueSpec::Fresh {
                key: (),
                value: value.unit(),
            },
        }
    }

    /// Fallibly map the key and (projected) value payloads.
    pub fn try_map<U, E>(
        self,
        key_f: impl FnOnce(T) -> Result<U, E>,
        value_f: impl FnOnce(T) -> Result<U, E>,
    ) -> Result<KeyValueSpec<U>, E> {
        Ok(match self {
            Self::Shared => KeyValueSpec::Shared,
            Self::Fresh { key, value } => KeyValueSpec::Fresh {
                key: key_f(key)?,
                value: value.try_map(value_f)?,
            },
        })
    }
}

impl<T> ValueSpec<T> {
    /// Drop the payload, keeping only the value source structure.
    pub fn unit(&self) -> ValueSpec {
        match self {
            Self::Projected(_) => ValueSpec::Projected(()),
            Self::RawKey => ValueSpec::RawKey,
            Self::StoredKey => ValueSpec::StoredKey,
        }
    }

    /// Fallibly map a projected value's payload.
    pub fn try_map<U, E>(self, f: impl FnOnce(T) -> Result<U, E>) -> Result<ValueSpec<U>, E> {
        Ok(match self {
            Self::Projected(value) => ValueSpec::Projected(f(value)?),
            Self::RawKey => ValueSpec::RawKey,
            Self::StoredKey => ValueSpec::StoredKey,
        })
    }
}

/// An [`AttentionShape`]'s structure: its flags and kinds, which decide its
/// graphs' topology. It holds no number.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AttentionForm<T = (), A = ()> {
    /// `I`, `U`: the gate.
    pub gate: GateSpec<T>,
    /// `F`, `VK`: whether the layer projects its own keys and values, and
    /// where its values come from.
    pub key_value: KeyValueSpec<T>,
    /// `NQ`, `N`, `NV`: the per-head RMS norms (a Shared layer's `N` is its
    /// `NQ`).
    pub query_norm: bool,
    pub key_norm: bool,
    pub value_norm: bool,
    /// `SK`: a sink logit per query head.
    pub sinks: bool,
    /// `RA`, `RT`, `RO`: the rotary layout and output rotary.
    pub rotary_adjacent: bool,
    pub rotary_trailing: bool,
    pub output_rotary: bool,
    /// `AB`: whether the queries are absorbed into the latent keys
    /// (`QueryKeys::Absorbed`), a read no F16-staged form attends.
    pub absorbed: Option<A>,
}

impl<T, A> AttentionForm<T, A> {
    /// `F`: whether the layer projects and appends its own keys and values.
    pub fn is_fresh(&self) -> bool {
        self.key_value.is_fresh()
    }

    /// Whether the projection has a value segment (`V > 0`).
    pub(crate) fn projects_values(&self) -> bool {
        self.key_value.value().is_some()
    }

    /// `VK`: whether the values are the stored keys.
    pub(crate) fn stored_key(&self) -> bool {
        self.key_value.is_stored_key()
    }

    /// `AB`: whether the queries are absorbed into the latent keys.
    pub fn is_absorbed(&self) -> bool {
        self.absorbed.is_some()
    }

    /// Drop the payloads, keeping only the structural form.
    pub fn unit(&self) -> AttentionForm {
        AttentionForm {
            gate: self.gate.unit(),
            key_value: self.key_value.unit(),
            query_norm: self.query_norm,
            key_norm: self.key_norm,
            value_norm: self.value_norm,
            sinks: self.sinks,
            rotary_adjacent: self.rotary_adjacent,
            rotary_trailing: self.rotary_trailing,
            output_rotary: self.output_rotary,
            absorbed: self.absorbed.as_ref().map(|_| ()),
        }
    }
}

/// An [`AttentionShape`]'s numbers: `D`, `KV`, `G`, `P`, `W` and `KS`. As
/// [`Dim`]s, with its [`AttentionForm`], they are the one owner of the
/// shape's arithmetic, which a graph's builder records and the shape's
/// own accessors evaluate at constants.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AttentionWidths<D> {
    /// `D`: the hidden width.
    pub hidden: D,
    /// `KV`: key/value heads.
    pub kv_heads: D,
    /// `G`: query heads per key/value head.
    pub group: D,
    /// `P`: rotated pairs of a head.
    pub rotary_pairs: D,
    /// `W = 2P + S`: the head width.
    pub width: D,
    /// `KS`: the picks each row reads from the layer's second, index-list
    /// source (its selection's `top`); 0 for a layer reading one source.
    /// The dense attending entries alone hold it.
    pub picks: D,
}

impl<D> Numbers<D> for AttentionWidths<D> {
    type Of<E> = AttentionWidths<E>;
    fn map<E>(self, f: &mut impl FnMut(D) -> E) -> AttentionWidths<E> {
        AttentionWidths {
            hidden: f(self.hidden),
            kv_heads: f(self.kv_heads),
            group: f(self.group),
            rotary_pairs: f(self.rotary_pairs),
            width: f(self.width),
            picks: f(self.picks),
        }
    }
}

/// `1` where `flag` holds, else `0`: a 0/1 axis.
pub(crate) fn axis(flag: bool) -> Dim {
    Dim::from(u64::from(flag))
}

impl AttentionWidths<Dim> {
    /// `KV · G`: the query heads.
    pub(crate) fn heads(&self) -> Dim {
        &self.kv_heads * &self.group
    }

    /// `I`: gate columns after each query head's.
    pub(crate) fn interleaved_gate<T, A>(&self, form: &AttentionForm<T, A>) -> Dim {
        match form.gate {
            GateSpec::Interleaved => self.width.clone(),
            GateSpec::None | GateSpec::Separate(..) => Dim::from(0),
        }
    }

    /// `U`: separate gate values per query head.
    pub(crate) fn separate_gate<T, A>(&self, form: &AttentionForm<T, A>) -> Dim {
        match form.gate {
            GateSpec::None | GateSpec::Interleaved => Dim::from(0),
            GateSpec::Separate(SeparateGate::Head, _) => Dim::from(1),
            GateSpec::Separate(SeparateGate::Element, _) => self.width.clone(),
        }
    }

    /// `Q`: query (and interleaved gate) projection rows.
    pub(crate) fn query_rows<T, A>(&self, form: &AttentionForm<T, A>) -> Dim {
        self.heads() * (&self.width + self.interleaved_gate(form))
    }

    /// `GR`: separate gate projection rows.
    pub(crate) fn gate_rows<T, A>(&self, form: &AttentionForm<T, A>) -> Dim {
        self.heads() * self.separate_gate(form)
    }

    /// `KV · W`: a row's keys or values.
    pub(crate) fn key_width(&self) -> Dim {
        &self.kv_heads * &self.width
    }

    /// `K`: key projection rows.
    pub(crate) fn key_rows<T, A>(&self, form: &AttentionForm<T, A>) -> Dim {
        match form.is_fresh() {
            true => self.key_width(),
            false => Dim::from(0),
        }
    }

    /// `V`: value projection rows.
    pub(crate) fn value_rows<T, A>(&self, form: &AttentionForm<T, A>) -> Dim {
        match form.projects_values() {
            true => self.key_width(),
            false => Dim::from(0),
        }
    }

    /// `S`: a head's unrotated columns.
    pub(crate) fn static_width(&self) -> Dim {
        &self.width - &self.rotary_pairs * 2
    }

    /// The projection entry's dimensions at `rows` rows, its query segment
    /// projecting `query_segment` rows: the query projection's rows, or a
    /// low-rank query's `rank` rows of `qr`.
    pub(crate) fn project_dimensions<T, A>(
        &self,
        form: &AttentionForm<T, A>,
        rows: Dim,
        query_segment: Dim,
    ) -> [(&'static str, Dim); 6] {
        [
            ("M", rows),
            ("D", self.hidden.clone()),
            ("Q", query_segment),
            ("GR", self.gate_rows(form)),
            ("K", self.key_rows(form)),
            ("V", self.value_rows(form)),
        ]
    }

    /// A projection of history rows alone: no query or gate outputs.
    pub(crate) fn key_value_dimensions<T, A>(
        &self,
        form: &AttentionForm<T, A>,
        rows: Dim,
    ) -> [(&'static str, Dim); 6] {
        let mut dimensions = self.project_dimensions(form, rows, Dim::from(0));
        dimensions[3].1 = Dim::from(0);
        dimensions
    }

    /// The static axes of the fused attention entries.
    pub(crate) fn mix_statics<T, A>(&self, form: &AttentionForm<T, A>) -> [(&'static str, Dim); 16] {
        [
            ("KV", self.kv_heads.clone()),
            ("G", self.group.clone()),
            ("P", self.rotary_pairs.clone()),
            ("S", self.static_width()),
            ("I", self.interleaved_gate(form)),
            ("U", self.separate_gate(form)),
            ("F", axis(form.is_fresh())),
            ("NQ", axis(form.query_norm)),
            ("N", axis(form.key_norm)),
            ("NV", axis(form.value_norm)),
            ("SK", axis(form.sinks)),
            ("RA", axis(form.rotary_adjacent)),
            ("RT", axis(form.rotary_trailing)),
            ("RO", axis(form.output_rotary)),
            ("VK", axis(form.stored_key())),
            ("AB", axis(form.is_absorbed())),
        ]
    }

    /// The dense fused entries' own static axes: whether they round keys
    /// (`rounds`) and the second source's picks, which no K8/V4 entry holds.
    pub(crate) fn dense_statics(&self, rounds: bool) -> [(&'static str, Dim); 2] {
        [("KR", axis(rounds)), ("KS", self.picks.clone())]
    }

    /// The fused entries' dimensions for `rows` rows over `history_rows`
    /// history rows read in `segments` visible spans.
    pub(crate) fn mix_dimensions<T, A>(
        &self,
        form: &AttentionForm<T, A>,
        rows: Dim,
        history_rows: Dim,
        segments: Dim,
    ) -> [(&'static str, Dim); 19] {
        let [kv, g, p, s, i, u, f, nq, n, nv, sk, ra, rt, ro, vk, ab] = self.mix_statics(form);
        [
            ("M", rows),
            ("T", history_rows),
            kv,
            g,
            p,
            s,
            i,
            u,
            f,
            nq,
            n,
            nv,
            sk,
            ra,
            rt,
            ro,
            vk,
            ab,
            ("R", segments),
        ]
    }
}

/// An attention operator's kernel binding. Structural segments (`gate`,
/// `key`, `value`, `absorbed`) carry their weight elements inside `shape.form`
/// ([`GateSpec<Element>`], [`KeyValueSpec<Element>`],
/// `Option<AbsorbedQueryBinding>`), so absent segments have no element
/// representation; their empty projection segments bind a zero-row view of the
/// query segment's weight and resolve via [`Self::gate_segment`],
/// [`Self::key_segment`], and [`Self::value_segment`] to
/// [`Self::query_segment`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AttentionBinding {
    pub shape: AttentionShape<Element, AbsorbedQueryBinding>,
    /// State-only projection omits query and gate segments statically.
    pub key_value_only: bool,
    pub norm: Element,
    /// The query heads' projection: a full query's, or a low-rank query's
    /// `up`.
    pub query: Element,
    /// A low-rank query's `qr` row (`QueryProjection::LowRank`); none for a
    /// full query.
    pub low_rank_query: Option<LowRankQueryBinding>,
    /// The output projection's (the second, `b`, of a grouped output).
    pub output: Element,
    pub activation: Element,
    /// How the block's history planes encode keys and values.
    pub history: magnitude_state::CodecSpec,
    pub tail: SublayerTail,
    /// A selected read's indexer (`HistoryReads::Selected`); none for a
    /// read of every visible row.
    pub selection: Option<SelectionBinding>,
    /// A grouped output's first product (`OutputProjection::GroupedLowRank`'s
    /// `a`); none for a full output projection.
    pub grouped: Option<GroupedOutputBinding>,
    /// The second source a row reads by its picks (`KS = shape.widths.picks`);
    /// none for a layer reading one source.
    pub picked: Option<PickedBinding>,
    /// True when the sublayer reads directly from a normless HyperConnection
    /// mix site (`InputForm::PLAIN`, no `WeightKind::InputNorm`).
    pub plain_input: bool,
    /// Active input basis when any attention projection weight is a trellis weight.
    pub input_basis: Option<magnitude_family_contracts::InputBasis>,
}

/// A layer's second source as its entries bind it: its own pooled rows
/// and indexer, its own indexer over another layer's rows and their index
/// keys (Reindex), or another layer's rows through that layer's picks. Its
/// rows are a one-head `[W]` plane in the activation element.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PickedBinding {
    Own(PooledBinding),
    /// Its indexer over part `part` of target block `source`'s pooled rows
    /// (`LayerRef::Pooled`) and their index keys.
    Reindex {
        source: u32,
        part: u32,
        indexer: IndexerBinding,
    },
    Reused,
}

impl PickedBinding {
    /// The layer's own history part its picked rows are
    /// (`LayerRef::Pooled { part, .. }`): its second source
    /// (`operators::attention::picked_source`).
    pub fn part(&self) -> u32 {
        match self {
            Self::Own(pooled) => pooled.part,
            Self::Reindex { .. } | Self::Reused => 1,
        }
    }

    /// The indexer the layer runs itself; none for reused picks.
    pub fn indexer(&self) -> Option<IndexerBinding> {
        match self {
            Self::Own(pooled) => Some(pooled.indexer),
            Self::Reindex { indexer, .. } => Some(*indexer),
            Self::Reused => None,
        }
    }
}

/// A layer's own pooled source (`pool_rows`; at rate 1
/// `attention_append_dense`), the projection of its rows' index keys (`indexer_keys`) and the indexer that picks its rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PooledBinding {
    /// The source's part of the layer's history (`LayerRef::Pooled`).
    pub part: u32,
    /// `RATE`: tokens per pooled row.
    pub rate: u64,
    /// The per-token projection's element and the softmax gate's (none for
    /// a mean pool).
    pub projection: Element,
    pub gate: Option<Element>,
    /// The pooled rows' norm (at rate 1, the index keys' projection's input
    /// norm, which forms the latent) and rounding.
    pub norm: Element,
    pub rounding: RoundingArgs,
    /// The index keys' projection of the latent and their norm.
    pub key: Element,
    pub key_norm: Element,
    pub indexer: IndexerBinding,
}

impl PooledBinding {
    /// `GT` ∈ {0, 1}: whether the pool is softmax-gated (it has a gate).
    pub fn gt(&self) -> u64 {
        u64::from(self.gate.is_some())
    }
}

/// An indexer (`selection.rs`): the row its query projects, its heads,
/// their width and its picks, its query's and head weights' elements, and
/// the candidates it scores. The most rows a row's list
/// holds (`N`) is its class's
/// ([`crate::operators::attention::list_scores`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct IndexerBinding {
    /// The row its query projects: `x`, or the low-rank query's `qr`.
    pub input: magnitude_family_contracts::IndexerInput,
    /// Optional centered LayerNorm `(weight, bias)` elements applied to the
    /// query input before `query` (`IndexerQuery::pre_norm`).
    pub pre_norm: Option<(Element, Element)>,
    pub heads: u64,
    pub width: u64,
    pub top: u64,
    /// `NQ` ∈ {0, 1}: whether the query heads have their own norm.
    pub query_norm: u64,
    pub query: Element,
    /// Whether `IndexerQuery` carries a second-level scale (unfused into its own `attention_project`).
    pub query_scaled: bool,
    /// The head weights' projection; none for uniform heads.
    pub head_weights: Option<Element>,
    pub candidates: CandidatesBinding,
    /// The trained roundings of its query rows (`indexer_score`) and of the
    /// keys it writes (`indexer_keys`); the keys' is none for keys it
    /// shares, which their owner writes.
    pub query_rounding: RoundingArgs,
    pub key_rounding: RoundingArgs,
}

/// The units an indexer scores (`Candidates`): every complete unit, those
/// of every complete unit while it also produces the candidate pool, or
/// those of the pool an earlier indexer produced.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CandidatesBinding {
    All,
    Produce(CandidatePool),
    Restrict(CandidatePool),
}

/// A candidate pool: `blocks` blocks of `block_units` units, listed for
/// the restricted indexers' `top` picks (`candidate_rows`' `K`, which fills
/// a pool of fewer units).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CandidatePool<D = u64> {
    pub blocks: D,
    pub block_units: D,
    pub top: D,
}

impl CandidatePool {
    /// [`CandidatePool::units`] of the model's pool.
    pub fn units(&self) -> u64 {
        constant(*self).units().fixed()
    }
}

impl CandidatePool<Dim> {
    /// The most units a row's pool list holds: its blocks' units, which
    /// the fill never exceeds (`top ≤ blocks · block_units`).
    pub(crate) fn units(&self) -> Dim {
        &self.blocks * &self.block_units
    }
}

impl<D> Numbers<D> for CandidatePool<D> {
    type Of<E> = CandidatePool<E>;
    fn map<E>(self, f: &mut impl FnMut(D) -> E) -> CandidatePool<E> {
        CandidatePool { blocks: f(self.blocks), block_units: f(self.block_units), top: f(self.top) }
    }
}

impl AttentionBinding {
    /// The output projection's input rows as `attention_output` reads them,
    /// `(Q, W)`: the attended heads, or a grouped output's `a` products.
    pub fn output_input(&self) -> (u64, u64) {
        match self.grouped {
            None => (self.shape.heads(), self.shape.widths.width),
            Some(grouped) => (grouped.shape.groups, grouped.shape.rank),
        }
    }
}

/// A grouped attention output's block-diagonal first product
/// (`project_rows` with G groups) and the element of its weight.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GroupedOutputBinding {
    pub shape: GroupedOutputShape,
    pub element: Element,
}

/// `project_rows`' axes of a grouped attention output: `groups` (G), each
/// projecting a run of `inputs` attended columns (K) to `rank` (N).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GroupedOutputShape {
    pub groups: u64,
    pub inputs: u64,
    pub rank: u64,
}

/// An absorbed query's per-head products (`project_rows` with one group a
/// head) and the element of their weight.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AbsorbedQueryBinding {
    pub shape: AbsorbedQueryShape,
    pub element: Element,
}

/// `project_rows`' axes of an absorbed query (`QueryKeys::Absorbed`): its
/// `heads` (G), each projecting its `width`-wide projected row (K) to the
/// `keys`-wide query the attention entries read (N, their `W`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AbsorbedQueryShape {
    pub heads: u64,
    pub width: u64,
    pub keys: u64,
}

impl AttentionBinding {
    /// A key-value-only copy of this binding with `norm` as its input norm.
    pub fn as_key_value_only(self, norm: Element) -> Self {
        Self {
            key_value_only: true,
            norm,
            ..self
        }
    }

    /// Separate gate projection's element; none when absent.
    pub fn gate(&self) -> Option<Element> {
        self.shape.form.gate.separate().copied()
    }

    /// Key projection's element; none when absent.
    pub fn key(&self) -> Option<Element> {
        self.shape.form.key_value.key().copied()
    }

    /// Value projection's element; none when absent.
    pub fn value(&self) -> Option<Element> {
        self.shape.form.key_value.value().copied()
    }

    /// An absorbed query's per-head products (`QueryKeys::Absorbed`); none
    /// for queries that meet the keys directly.
    pub fn absorbed(&self) -> Option<AbsorbedQueryBinding> {
        self.shape.form.absorbed
    }

    /// The weight the projection's query segment reads: the query's, or a
    /// low-rank query's `down`.
    pub fn query_segment(&self) -> Element {
        self.low_rank_query
            .map_or(self.query, |low_rank| low_rank.down)
    }

    /// The weight the projection's gate segment reads: its own, or the query
    /// segment's when absent.
    pub fn gate_segment(&self) -> Element {
        self.gate().unwrap_or_else(|| self.query_segment())
    }

    /// The weight the projection's key segment reads: its own, or the query
    /// segment's when absent.
    pub fn key_segment(&self) -> Element {
        self.key().unwrap_or_else(|| self.query_segment())
    }

    /// The weight the projection's value segment reads: its own, or the query
    /// segment's when absent.
    pub fn value_segment(&self) -> Element {
        self.value().unwrap_or_else(|| self.query_segment())
    }

    /// Whether this attention layer fuses its selected-read indexer query (`IQ`)
    /// into segment 4 of the main `attention_project` launch.
    ///
    /// Requires the indexer query to read the same RMS-normalized hidden input
    /// as Q/K/V (`IndexerInput::Hidden`, no `pre_norm`), an attending launch
    /// (`!key_value_only`), and a matching rounded operand recipe.
    pub fn fuses_indexer_query(&self) -> bool {
        let Some(selection) = self.selection else {
            return false;
        };
        if self.key_value_only
            || selection.indexer.pre_norm.is_some()
            || !matches!(
                selection.indexer.input,
                magnitude_family_contracts::IndexerInput::Hidden
            )
        {
            return false;
        }
        let recipe = self.query_segment().operand_recipe();
        let iq_rot = self.input_basis.is_some() && selection.indexer.query.is_trellis();
        recipe == seismic::OperandRecipe::Rounded
            && selection.indexer.query.operand_recipe() == recipe
            && !selection.indexer.query_scaled
            && self.main_rht_homogeneous()
            && self.rht_in() == iq_rot
    }

    /// Whether this attention layer fuses its selected-read pooled indexer key
    /// (`IK`) into segment 5 of the main `attention_project` launch.
    ///
    /// Independent of `IQ` (and `IndexerQuery::pre_norm`): `IK` always reads
    /// the main RMS-normalized hidden input whenever there is no key pool gate,
    /// no second-level scale on `IndexerKey`, and the key projection matches the
    /// rounded operand recipe and basis rotation.
    pub fn fuses_indexer_key(&self) -> bool {
        let Some(selection) = self.selection else {
            return false;
        };
        if selection.keys.gate.is_some() || selection.keys.projection_scaled {
            return false;
        }
        let recipe = self.query_segment().operand_recipe();
        let ik_rot = self.input_basis.is_some() && selection.keys.projection.is_trellis();
        recipe == seismic::OperandRecipe::Rounded
            && selection.keys.projection.operand_recipe() == recipe
            && self.main_rht_homogeneous()
            && self.rht_in() == ik_rot
    }

    /// The weight segment 4 (`indexer_query_weight`) reads: the selected read's
    /// indexer query weight when fused, else `query_segment()`.
    pub fn indexer_query_segment(&self) -> Element {
        if self.fuses_indexer_query() {
            self.selection
                .expect("fuses_indexer_query implies selection")
                .indexer
                .query
        } else {
            self.query_segment()
        }
    }

    /// The weight segment 5 (`indexer_key_weight`) reads: the selected read's
    /// pooled key projection weight when fused, else `query_segment()`.
    pub fn indexer_key_segment(&self) -> Element {
        if self.fuses_indexer_key() {
            self.selection
                .expect("fuses_indexer_key implies selection")
                .keys
                .projection
        } else {
            self.query_segment()
        }
    }

    /// The output element `IY` of segment 5 (`indexer_key`): F32 when fused
    /// (grouped pooled keys), else `activation`.
    pub fn indexer_key_output(&self) -> Element {
        if self.fuses_indexer_key() {
            Element::f32()
        } else {
            self.activation
        }
    }

    /// `IQ`: the rows segment 4 (`indexer_query`) projects when fused.
    pub fn indexer_query_rows(&self) -> u64 {
        if self.fuses_indexer_query() {
            let indexer = self
                .selection
                .expect("fuses_indexer_query implies selection")
                .indexer;
            indexer.heads * indexer.width
        } else {
            0
        }
    }

    /// `IK`: the rows segment 5 (`indexer_key`) projects when fused.
    pub fn indexer_key_rows(&self) -> u64 {
        if self.fuses_indexer_key() {
            self.selection
                .expect("fuses_indexer_key implies selection")
                .indexer
                .width
        } else {
            0
        }
    }

    /// `Q`: the rows its query projection (a low-rank query's up) yields:
    /// the attended query rows, or an absorbed query's heads at their own
    /// width (`AttentionBlock::query_projection_rows`).
    pub fn query_rows(&self) -> u64 {
        self.absorbed()
            .map_or(self.shape.query_rows(), |absorbed| absorbed.shape.heads * absorbed.shape.width)
    }

    /// The rows its projection's query segment yields: the query rows, or a
    /// low-rank query's `rank`.
    pub fn query_segment_rows(&self) -> u64 {
        self.low_rank_query.map_or(self.query_rows(), |low_rank| low_rank.rank)
    }

    /// Whether every present segment in the main unmasked `attention_project`
    /// (`Q`, optional `G`, optional `K`, optional `V`) is a trellis weight.
    fn all_main_segments_trellis(&self) -> bool {
        self.query_segment().is_trellis()
            && self.gate().is_none_or(|e| e.is_trellis())
            && self.key().is_none_or(|e| e.is_trellis())
            && self.value().is_none_or(|e| e.is_trellis())
    }

    /// Whether any present segment in the main unmasked `attention_project` is
    /// a trellis weight.
    fn any_main_segment_trellis(&self) -> bool {
        self.query_segment().is_trellis()
            || self.gate().is_some_and(|e| e.is_trellis())
            || self.key().is_some_and(|e| e.is_trellis())
            || self.value().is_some_and(|e| e.is_trellis())
    }

    /// Whether every present segment in the main unmasked `attention_project`
    /// agrees on basis rotation (all rotated or all unrotated).
    fn main_rht_homogeneous(&self) -> bool {
        self.input_basis.is_none()
            || self.all_main_segments_trellis()
            || !self.any_main_segment_trellis()
    }

    /// Whether the main `attention_project` (Q/G/K/V) consumes rotated input.
    ///
    /// Requires every active segment sharing this unmasked prologue to be
    /// trellis so an unrotated segment is never silently rotated.
    pub fn rht_in(&self) -> bool {
        self.input_basis.is_some() && self.all_main_segments_trellis()
    }

    /// Whether `attention_output` (`o_proj`) consumes rotated attended rows.
    pub fn rht_out(&self) -> bool {
        self.input_basis.is_some() && self.output.is_trellis()
    }

    /// Whether an unfused selected-read `IndexerKey` (and its optional shared
    /// pool gate) consumes rotated input.
    ///
    /// Both segments share one unmasked `attention_project` prologue, so rotation
    /// applies only when both agree.
    pub fn rht_indexer_key(&self) -> bool {
        self.input_basis.is_some()
            && !self.fuses_indexer_key()
            && self.selection.is_some_and(|sel| {
                sel.keys.projection.is_trellis() && sel.keys.gate.is_none_or(|g| g.is_trellis())
            })
    }

    /// Whether an unfused selected-read `IndexerQuery` (over `Hidden`) consumes rotated input.
    pub fn rht_indexer_query(&self) -> bool {
        self.input_basis.is_some()
            && !self.fuses_indexer_query()
            && self.selection.is_some_and(|sel| {
                matches!(
                    sel.indexer.input,
                    magnitude_family_contracts::IndexerInput::Hidden
                ) && sel.indexer.query.is_trellis()
            })
    }

    /// Static basis rotation mode (`1` fixed `RHT256`, `2` pure `WHT256`) when
    /// `input_basis` is a static mode that fuses directly into dense kernels.
    pub fn static_rht_mode(&self) -> Option<u64> {
        self.input_basis.and_then(|b| b.static_rht_mode())
    }

    /// Static `RHT` mode fused into the main `attention_project` (`0` = none).
    pub fn fused_rht_in(&self) -> u64 {
        if self.rht_in()
            && self.query_segment().operand_recipe() == seismic::OperandRecipe::Rounded
        {
            self.static_rht_mode().unwrap_or(0)
        } else {
            0
        }
    }

    /// Static `RHT` mode fused into `attention_output` (residual tail) or
    /// `project_rows` (post-norm / gated post-norm tail) (`0` = none).
    pub fn fused_rht_out(&self) -> u64 {
        if self.rht_out()
            && self.output.operand_recipe() == seismic::OperandRecipe::Rounded
        {
            self.static_rht_mode().unwrap_or(0)
        } else {
            0
        }
    }

    /// Static `RHT` mode fused into unfused `IndexerKey` `attention_project`.
    pub fn fused_rht_ik(&self) -> u64 {
        if self.rht_indexer_key()
            && self.selection.is_some_and(|sel| {
                sel.keys.projection.operand_recipe() == seismic::OperandRecipe::Rounded
            })
        {
            self.static_rht_mode().unwrap_or(0)
        } else {
            0
        }
    }

    /// Static `RHT` mode fused into unfused `IndexerQuery` `attention_project`.
    pub fn fused_rht_iq(&self) -> u64 {
        if self.rht_indexer_query()
            && self.selection.is_some_and(|sel| {
                sel.indexer.query.operand_recipe() == seismic::OperandRecipe::Rounded
            })
        {
            self.static_rht_mode().unwrap_or(0)
        } else {
            0
        }
    }

    pub fn needs_external_rht_in(&self) -> bool {
        self.rht_in() && self.fused_rht_in() == 0
    }

    pub fn needs_external_rht_out(&self) -> bool {
        self.rht_out() && self.fused_rht_out() == 0
    }

    pub fn needs_external_rht_ik(&self) -> bool {
        self.rht_indexer_key() && self.fused_rht_ik() == 0
    }

    pub fn needs_external_rht_iq(&self) -> bool {
        self.rht_indexer_query() && self.fused_rht_iq() == 0
    }

    /// Whether any projection in this attention layer uses online RHT (fused or external).
    pub fn uses_rht(&self) -> bool {
        self.rht_in() || self.rht_out() || self.rht_indexer_key() || self.rht_indexer_query()
    }
}

/// A low-rank query's `qr` row: the attention projection's query segment
/// projects its `rank` rows through `down`; widened to F32
/// (`widen_rows`), a second `attention_project` normalizes them by `norm`
/// in its prologue and projects them through the query weight.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LowRankQueryBinding {
    pub rank: u64,
    pub down: Element,
    pub norm: Element,
}

/// The indexer of a selected attention read over the layer's token rows
/// (`HistoryReads::Selected` of its first source): its pooled keys
/// (`pool_rows` into the keys' Window and Block, [`SelectionKeysBinding`])
/// and the indexer that scores and picks their units (`selection.rs`),
/// whose picks become the reads attention takes (`unit_reads`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SelectionBinding {
    pub shape: SelectionShape,
    pub keys: SelectionKeysBinding,
    pub indexer: IndexerBinding,
}

/// A selected read's pooled keys (`IndexerKeys::Pooled`, unrounded): the
/// per-token key projection's element and the softmax gate's (none for a
/// mean pool), whether the gate has a per-place term (`PR` = rate), and the
/// keys' norm: on the pooled key, or per token with its bias (`TN`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SelectionKeysBinding {
    pub projection: Element,
    /// Whether `IndexerKey` carries a second-level scale (unfused into its own `attention_project`).
    pub projection_scaled: bool,
    pub gate: Option<Element>,
    pub place: bool,
    pub norm: Element,
    pub token_norm: bool,
}

impl SelectionKeysBinding {
    /// `GT` ∈ {0, 1}: whether the pool is softmax-gated.
    pub fn gt(&self) -> u64 {
        u64::from(self.gate.is_some())
    }

    /// `PR`: the per-place gate term's rows, `rate` when it has one.
    pub fn pr(&self, rate: u64) -> u64 {
        if self.place { rate } else { 0 }
    }

    /// `TN` ∈ {0, 1}: whether the keys are normed per token.
    pub fn tn(&self) -> u64 {
        u64::from(self.token_norm)
    }
}

/// A selected read's static axes: units of `block` keys, which a row past
/// its indexer's `top` complete ones reads the best of, and its tail.
/// Prefill rows read their units through a bitmap of `words` 32-unit words
/// (`B`), enough for every unit of the served context.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SelectionShape {
    pub block: u64,
    pub words: u64,
}

impl SelectionShape {
    /// `N`: the units a row scores, at most every unit the bitmap covers.
    pub fn units(&self) -> u64 {
        self.words * 32
    }
}

/// How a sublayer's output projection joins the residual stream (the
/// contract's `OutputForm`): added by the operator's own output entry, or
/// projected to F32 and added through a row op that normalizes it first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SublayerTail {
    Residual,
    /// `(residual + RMS(projection)·norm)·scale`, the norm weight's element;
    /// `scaled` when the scale is the layer's output scale (else 1).
    PostNorm {
        norm: Element,
        scaled: bool,
    },
    /// `r_gate(gate)·residual + sigmoid(gate)·RMS(projection)·norm`, the norm
    /// and residual-scale weights' elements (`OutputForm::GatedPostNorm`).
    GatedPostNorm {
        norm: Element,
        gate: Element,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RecurrentBinding {
    pub key_heads: u64,
    pub value_heads: u64,
    pub width: u64,
    pub convolution_width: u64,
    /// Log-decays per value head and row (`GatedDelta::decay_width`).
    pub decay_width: u64,
    /// The epsilon of the q and k L2 norms (`GatedDelta::key_norm_epsilon`),
    /// as `f32` bits: the entries' `norm_epsilon`.
    pub key_norm_epsilon: u32,
    /// The output gate's code (`gated_delta::gate_function`): the entries'
    /// `gate_function`.
    pub gate_function: i32,
    pub norm: Element,
    pub qkv: Element,
    pub gate: Element,
    pub alpha: Element,
    pub beta: Element,
    pub recurrent_norm: Element,
    pub output: Element,
    pub activation: Element,
    pub form: RecurrentForm,
    /// True when the sublayer reads directly from a normless HyperConnection
    /// mix site (`InputForm::PLAIN`, no `WeightKind::InputNorm`).
    pub plain_input: bool,
    /// Active input basis when any recurrent projection weight is a trellis weight.
    pub input_basis: Option<magnitude_family_contracts::InputBasis>,
}

impl RecurrentBinding {
    /// Whether `qkv`/`gate` consume rotated input.
    pub fn rht_qkv_gate(&self) -> bool {
        self.input_basis.is_some() && (self.qkv.is_trellis() || self.gate.is_trellis())
    }

    /// Whether `alpha`/`beta` stay unrotated and splice into `gated_delta_project` output.
    pub fn rht_splice_ab(&self) -> bool {
        self.rht_qkv_gate() && (!self.alpha.is_trellis() || !self.beta.is_trellis())
    }

    /// Whether `output` (`gdn_out`) consumes rotated gated rows.
    pub fn rht_out(&self) -> bool {
        self.input_basis.is_some() && self.output.is_trellis()
    }

    /// Static basis rotation mode (`1` fixed `RHT256`, `2` pure `WHT256`) when
    /// `input_basis` is a static mode that fuses directly into dense kernels.
    pub fn static_rht_mode(&self) -> Option<u64> {
        self.input_basis.and_then(|b| b.static_rht_mode())
    }

    /// Bitmask of segments in `(qkv, gate, alpha, beta)` that consume rotated input.
    pub fn rht_in_mask(&self) -> u64 {
        if self.input_basis.is_none() {
            return 0;
        }
        u64::from(self.qkv.is_trellis())
            | (u64::from(self.gate.is_trellis()) << 1)
            | (u64::from(self.alpha.is_trellis()) << 2)
            | (u64::from(self.beta.is_trellis()) << 3)
    }

    /// Static `(RHT, RHT_MASK)` fused into `gated_delta_project*` (`(0, 0)` = none).
    pub fn fused_rht_in(&self) -> (u64, u64) {
        let mask = self.rht_in_mask();
        if mask != 0
            && matches!(self.form, RecurrentForm::PerHead)
            && self.qkv.operand_recipe() == seismic::OperandRecipe::Rounded
        {
            self.static_rht_mode()
                .map_or((0, 0), |mode| (mode, mask))
        } else {
            (0, 0)
        }
    }

    /// Static `RHT` mode fused into `attention_output` (`0` = none).
    pub fn fused_rht_out(&self) -> u64 {
        if self.rht_out() && self.output.operand_recipe() == seismic::OperandRecipe::Rounded {
            self.static_rht_mode().unwrap_or(0)
        } else {
            0
        }
    }

    pub fn needs_external_rht_in(&self) -> bool {
        self.rht_qkv_gate() && self.fused_rht_in().0 == 0
    }

    pub fn needs_external_splice_ab(&self) -> bool {
        self.rht_splice_ab() && self.fused_rht_in().0 == 0
    }

    pub fn needs_external_rht_out(&self) -> bool {
        self.rht_out() && self.fused_rht_out() == 0
    }

    /// Whether any projection in this recurrent layer uses online RHT (fused or external).
    pub fn uses_rht(&self) -> bool {
        self.rht_in_mask() != 0 || self.rht_out()
    }
    /// Value head width (`DV`): `value_width` for DeltaProduct, else `width`.
    pub const fn value_width(&self) -> u64 {
        match self.form {
            RecurrentForm::DeltaProduct { value_width, .. } => value_width,
            RecurrentForm::PerHead | RecurrentForm::PerChannel { .. } => self.width,
        }
    }

    /// Householder reflection steps per token (`P`): `householder_steps` for
    /// DeltaProduct, else `1`.
    pub const fn householder_steps(&self) -> u64 {
        match self.form {
            RecurrentForm::DeltaProduct { householder_steps, .. } => householder_steps,
            RecurrentForm::PerHead | RecurrentForm::PerChannel { .. } => 1,
        }
    }

    /// Whether this binding dispatches to the Gated DeltaProduct entries.
    pub const fn is_delta_product(&self) -> bool {
        matches!(self.form, RecurrentForm::DeltaProduct { .. })
    }

    /// Convolved QKV channels `(1 + P) * NK * DK + P * NV * DV`.
    pub const fn channels(&self) -> u64 {
        let p = self.householder_steps();
        (1 + p) * self.key_heads * self.width + p * self.value_heads * self.value_width()
    }
}

/// How a recurrent layer forms its decay and output-gate inputs, which
/// decides its entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RecurrentForm {
    /// Gated DeltaNet: one softplus decay per value head and the full
    /// output-gate projection; `gated_delta_project` publishes every input of
    /// the `gated_delta_*` state entries.
    PerHead,
    /// Gated DeltaProduct (Mistral 5): rectangular `[NV, DV, DK]` state,
    /// `householder_steps` rank-1 Householder reflections per token, optional
    /// log-decay floor `decay_min` (as `f32` bits, `-inf` when absent), and
    /// `GateBeforeNorm` (`[NV * DV]` recurrent norm).
    DeltaProduct {
        value_width: u64,
        householder_steps: u64,
        decay_min: u32,
    },
    /// Kimi Delta Attention: one bounded decay per key channel. `gate` and
    /// `alpha` are the low-rank down projections, which `attention_project`
    /// publishes with qkv and beta, and `project_rows` expands their products
    /// through these up projections for the `kimi_delta_*` state entries.
    /// `gate_rank` and `alpha_rank` are the down projections' rows
    /// (`gated_delta::ranks`), `attention_project`'s gate and key segments.
    /// `decay_lower` is the bounded decay's lower bound
    /// (`gated_delta::decay_lower`) as `f32` bits: the entries' `decay_lower`.
    PerChannel {
        decay_lower: u32,
        gate_up: Element,
        alpha_up: Element,
        gate_rank: u64,
        alpha_rank: u64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DenseBinding {
    /// The expansion width (`F`), a static of the specializations: layers
    /// of different widths (Gemma's double-wide layers) need their own.
    pub features: u64,
    pub norm: Element,
    /// Absent for non-gated (`FeedForwardUp::Plain`) dense feed-forwards.
    pub gate: Option<Element>,
    pub up: Element,
    pub down: Element,
    pub activation: Element,
    /// The semantic activation code of the expansion (functions.seismic).
    pub function: i32,
    /// The expansion's `glu` clamp.
    pub limit: Option<magnitude_family_contracts::GluLimit>,
    pub tail: SublayerTail,
    pub scales: DenseScales,
    /// True when reading directly from a normless HyperConnection mix site (`InputForm::PLAIN`).
    pub plain_input: bool,
    /// Active input basis when any dense FFN projection is a trellis weight.
    pub input_basis: Option<magnitude_family_contracts::InputBasis>,
}

impl DenseBinding {
    /// Whether `gate`/`up` consume rotated input.
    pub fn rht_up(&self) -> bool {
        self.input_basis.is_some()
            && (self.gate.is_some_and(|e| e.is_trellis()) || self.up.is_trellis())
    }

    /// Whether `down` consumes rotated product.
    pub fn rht_down(&self) -> bool {
        self.input_basis.is_some() && self.down.is_trellis()
    }

    /// Static basis rotation mode (`1` fixed `RHT256`, `2` pure `WHT256`) when
    /// `input_basis` is a static mode that fuses directly into dense kernels.
    pub fn static_rht_mode(&self) -> Option<u64> {
        self.input_basis.and_then(|b| b.static_rht_mode())
    }

    /// Static `RHT` mode fused into gated `dense_expand` (`0` = none).
    pub fn fused_rht_up(&self) -> u64 {
        if self.rht_up()
            && self
                .gate
                .is_some_and(|g| g.operand_recipe() == seismic::OperandRecipe::Rounded)
            && self.up.operand_recipe() == seismic::OperandRecipe::Rounded
        {
            self.static_rht_mode().unwrap_or(0)
        } else {
            0
        }
    }

    /// Static `RHT` mode fused into post-norm `project_rows` for `down` (`0` = none).
    pub fn fused_rht_down(&self) -> u64 {
        if self.rht_down()
            && !matches!(self.tail, SublayerTail::Residual)
            && self.down.operand_recipe() == seismic::OperandRecipe::Rounded
        {
            self.static_rht_mode().unwrap_or(0)
        } else {
            0
        }
    }

    /// Whether `gate`/`up` require an external `block_fwht_256` launch.
    pub fn needs_external_rht_up(&self) -> bool {
        self.rht_up() && self.fused_rht_up() == 0
    }

    /// Whether `down` requires an external `block_fwht_256` launch.
    pub fn needs_external_rht_down(&self) -> bool {
        self.rht_down() && self.fused_rht_down() == 0
    }

    /// Whether any projection in this dense FFN uses online RHT (fused or external).
    pub fn uses_rht(&self) -> bool {
        self.rht_up() || self.rht_down()
    }
}

/// The extents of a dense feed-forward's per-tensor accumulator-scale ports
/// (`dense_expand`/`dense_up` gate and up, `dense_output` or the post-norm
/// tail's `project_rows` down): 1 where the weight has a resident
/// second-level scale, else 0.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DenseScales {
    pub gate: u64,
    pub up: u64,
    pub down: u64,
}

/// A dense branch beside a general routed branch
/// (`operators::DenseBesideRouted`): the dense branch's expansion and its
/// down projection into F32, the routed branch summed onto zeros, and
/// `moe_tail`, which normalizes each branch, their sum, and adds it through
/// the sublayer's post-norm tail (scaled or not). `norm` is the element of
/// all three tail norms.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ParallelBinding {
    pub hidden: u64,
    pub dense: DenseBranchBinding,
    pub routed: crate::operators::routed::GeneralRoutedBinding,
    pub norm: Element,
    pub scaled: bool,
}

/// The dense branch of a [`ParallelBinding`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DenseBranchBinding {
    /// The expansion width (`F`).
    pub features: u64,
    pub norm: Element,
    pub gate: Element,
    pub up: Element,
    pub down: Element,
    pub activation: Element,
    pub function: i32,
    /// The expansion's `glu` clamp.
    pub limit: Option<magnitude_family_contracts::GluLimit>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RoutedBinding {
    pub hidden: u64,
    pub experts: u64,
    /// Physical local expert stack extent (`routed.expert_down.shape[0]`, equal
    /// to `experts` on `P=1` / `FeatureSplit`, or `owned.len()` on `ExpertOwned`).
    /// Included in `Eq`/`Hash` so preparation and kernel caches distinguish
    /// asymmetric expert ownership ranges.
    pub local_experts: u64,
    pub selected: u64,
    pub features: u64,
    pub shared: u64,
    pub normalize_selected: bool,
    pub norm: Element,
    pub router: Element,
    pub expert_gate: Element,
    pub expert_up: Element,
    pub expert_down: Element,
    pub shared_gate: Element,
    pub shared_up: Element,
    pub shared_down: Element,
    pub activation: Element,
    /// The experts' per-expert scale ports.
    pub scales: crate::ExpertScales,
    /// The shared expert's gate, up, and down accumulator-scale port extents
    /// (`0`: absent, `1`: per-tensor, `S`/`H`: per-row).
    pub shared_scales: [u64; 3],
    /// Whether this layer rotates routed expert inputs with `block_fwht_256` (`rht256` / `wht256`).
    pub input_basis: bool,
    /// Static 256-lane basis mode (`0`: none / custom seed, `1`: fixed
    /// `RHT256_NEG_MASK`, `2`: pure `WHT256`) fused into decode routed kernels.
    pub expert_rht: u64,
    /// Static 256-lane basis mode fused into shared expert gate/up kernels.
    pub shared_rht_up: u64,
    /// Static 256-lane basis mode fused into shared expert down kernels.
    pub shared_rht_down: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ReadoutBinding {
    pub norm: Element,
    pub head: ReadoutHead,
    pub activation: Element,
    /// Active input basis when the packed output head is a trellis weight.
    pub input_basis: Option<magnitude_family_contracts::InputBasis>,
}

impl ReadoutBinding {
    /// Static `RHT` mode fused into `readout_head_rows` (`0` = none).
    pub fn fused_rht(&self) -> u64 {
        if self.head.packed().element.operand_recipe() != seismic::OperandRecipe::Rounded {
            return 0;
        }
        self.input_basis
            .and_then(|b| b.static_rht_mode())
            .unwrap_or(0)
    }

    /// Whether the readout head requires an external `block_fwht_256` launch.
    pub fn needs_external_rht(&self) -> bool {
        self.input_basis.is_some() && self.fused_rht() == 0
    }
}

/// How the plan places the vocabulary projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReadoutHead {
    /// The output projection's resident element and the extent of its
    /// accumulator-scale port.
    Packed { weight: Element, weight_scale: u64 },
    /// Stored as its planes: certified classes run the bounded levels.
    Qualified { weight: Element, weight_scale: u64 },
}

impl ReadoutHead {
    pub fn packed(self) -> ScalableWeight {
        match self {
            Self::Packed {
                weight,
                weight_scale,
            }
            | Self::Qualified {
                weight,
                weight_scale,
            } => ScalableWeight {
                element: weight,
                scale: weight_scale,
                scale_rows: 0,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FeaturesBinding {
    pub norm: Element,
    pub activation: Element,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HeadBinding {
    pub streams: Option<crate::operators::streams::StreamsBinding>,
    pub conditioning: Element,
    pub embedding_table: Element,
    pub embedding_norm: Element,
    pub hidden_norm: Element,
    pub combine: Element,
    pub attention: AttentionBinding,
    pub feed_forward: FeedForwardProgramSlot,
    pub output_norm: Element,
    pub projection: ReadoutHead,
    /// Active input basis when the shared target vocabulary projection is a
    /// trellis weight.
    pub projection_input_basis: Option<magnitude_family_contracts::InputBasis>,
    /// Coarse-to-exact shortlist readout strategy when planned for this head
    /// block (separate `DraftOutput` or zero-VRAM in-place Elastic Chunk-0).
    pub shortlist: Option<crate::DraftShortlist>,
    pub activation: Element,
}

impl HeadBinding {
    /// Static `RHT` mode fused into `readout_project_rows` (`0` = none).
    pub fn fused_projection_rht(&self) -> u64 {
        if self.projection.packed().element.operand_recipe() != seismic::OperandRecipe::Rounded {
            return 0;
        }
        self.projection_input_basis
            .and_then(|b| b.static_rht_mode())
            .unwrap_or(0)
    }

    /// Whether the head's vocabulary projection requires an external `block_fwht_256` launch.
    pub fn needs_external_projection_rht(&self) -> bool {
        self.projection_input_basis.is_some() && self.fused_projection_rht() == 0
    }
}

/// One reader of a projection scope stored as its views: the reader's listed
/// selected-row classes run the certified levels, and its other reads the
/// views' full pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadoutClassChoice {
    pub scope: WeightScope,
    pub norm_scope: WeightScope,
    pub prepared: bool,
    pub rows: Vec<u64>,
}

/// What a load is planned to hold in host RAM at its most, by what holds
/// it. Each term is derived from what is planned; what a load holds on the
/// host that no term here names (its prepared kernels and their records,
/// its domain's bookkeeping) is outside the plan, so the sum is at most the
/// load's host peak.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostPeak {
    /// The host-resident gathered tables.
    pub tables: u64,
    /// The largest weight the host prepares or places, held whole while it
    /// is imported ([`ModelLoadPlan::host_staging_peak_bytes`]).
    pub staging: u64,
    /// The sealed graphs' plans, held from sealing on.
    pub sealed_graphs: u64,
    /// The sealed graphs' bound instances, made when the domain is
    /// allocated, after the import.
    pub bound_graphs: u64,
}

impl HostPeak {
    /// What a load holds on the host that no term names, by holder. Each
    /// is real growth of a load that whatever is held to the planned peak
    /// is not given: a search refused for bytes names them, so that what
    /// its ceiling lacks can be read against what would supply it.
    pub const UNPLANNED: &'static [&'static str] = &[
        "prepared kernels: loaded modules, their records and receipts",
        "sealing span beyond its planned terms: readout graphs, head, draft, shared-head and \
         vision graphs, and what certification leaves live",
        "bindings of the readout, head, draft, shared-head and vision graphs",
        "graph pools and residency bookkeeping",
        "warm-up",
        "allocator rounding of every planned block",
    ];

    /// The planned host peak. Graphs are sealed before the import begins
    /// and bound after it ends, so the tables and the sealed plans are held
    /// with the staged weight during the import and with the bound
    /// instances after it: the larger of the two.
    pub fn bytes(&self) -> Result<u64, String> {
        self.tables
            .checked_add(self.process_bytes()?)
            .ok_or_else(|| "planned host peak overflows".to_owned())
    }

    /// The part of the planned host peak that is the load process's own
    /// memory: everything but the tables. A host table is read by row from
    /// its artifact (`HostTable` holds the file and an offset), so its
    /// bytes are the system's cache of that file, a claim on system RAM
    /// that no process's footprint counts. What a process may hold and
    /// stay under the load is this.
    pub fn process_bytes(&self) -> Result<u64, String> {
        self.sealed_graphs
            .checked_add(self.staging.max(self.bound_graphs))
            .ok_or_else(|| "planned host peak overflows".to_owned())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WeightSlot {
    Target(usize),
    Head(usize),
    Vision(usize),
}

/// Planned weights and head-specific facts for a selected drafter component.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct HeadWeightsPlan {
    pub(super) weights: Vec<WeightPlan>,
    /// Whether the selected drafter is a draft head that keeps its own
    /// history (`HeadHistory::Own`): an embedded head a front pass's chain
    /// runs on (`ModelLoadPlan::fronts`).
    pub(super) own_history: bool,
    /// Width of raw F32 residual conditioning requested by the selected head.
    pub(super) residual_conditioning: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelLoadPlan {
    pub(super) target: Vec<WeightPlan>,
    pub(super) head: Option<HeadWeightsPlan>,
    pub(super) vision: Option<Vec<WeightPlan>>,
    /// The target's host-resident gathered tables.
    pub(super) host_tables: Vec<HostTablePlan>,
    /// The lossless readout views a scope may be stored as. They are not
    /// resident requirements until a reader's choice stores its scope as them.
    pub(super) readout_candidates: Vec<WeightPlan>,
    pub(super) readout_choices: Vec<ReadoutClassChoice>,
    /// The output projections of the scopes stored as planes
    /// ([`ModelLoadPlan::finalize_readout`]): planned, so bindings that name
    /// them stand and their demand is derived, and not placed. A weight has
    /// one stored form.
    pub(super) unplaced_output: Vec<WeightPlan>,
    /// The streamed (`DeviceTable`) fallback for an untied target embedding
    /// opportunistically held whole on Metal (`Layout::Rows32`) for non-chained
    /// loads: swapped back into `target` via [`Self::with_streamed_embedding`]
    /// when a load streams experts from a partial bank (so embedding bytes
    /// never steal resident expert slots) or needs the headroom to fit whole.
    pub(super) streamed_embedding: Option<WeightPlan>,
    /// The expert bank of a load that streams its routed experts
    /// (`with_expert_bank`): the target's expert stacks are `Banked`.
    pub(super) bank: Option<super::ExpertBankPlan>,
    /// The backend whose native import entries write the weights through
    /// record ports (`with_record_ports`), which on a backend that binds
    /// record tables leaves each imported weight's storage holding one
    /// (`WeightPlan::record_table_entries`); none of a load no native
    /// entry imports.
    pub(super) record_ports: Option<seismic::BackendName>,
    /// Whether the load traces its routes: any expert bank it streams
    /// through records them (`ExpertBankPlan::recording`), whatever bank a
    /// plan builds of it.
    pub(super) recorded_routes: bool,
    /// The widest decode step (rows) the load's expert bank sizes its decode
    /// demand and staging reserves for (`1..=VERIFY_ROWS`), avoiding VRAM/UMA
    /// over-reservation on plain decode or narrower drafting windows.
    pub(super) decode_rows: u64,
    /// The most chained passes one native head launch executes
    /// ([`super::PlannedMethod::head_steps`]): sizes a banked head's routing
    /// records so a multi-step MTP head group never exceeds the bank's flight
    /// ring even when prompt `places` is smaller.
    pub(super) head_steps: u64,
    /// Target-prefill graph submission policy bound once from device capability
    /// (`ExecutionPlanDraft::prepare`).
    pub(super) prefill_submission: crate::programs::graph::PrefillSubmission,
    /// Whether the settled prompt-group pass width requires parking the
    /// drafter's resident weights in host RAM during single-stream target
    /// prefill (discrete GPU where `idle_class > pass_room` and host RAM
    /// holds the parked copy).
    pub(super) parks_drafter_for_prefill: bool,
    /// Rank-local target readout vocabulary width when target readout is
    /// compute- or row-sharded across ranks (`P >= 2`). Overrides
    /// `definition.decoder.active_vocabulary()` for target readout and target
    /// selection kernels only; rank-0 drafter kernels continue to use the full
    /// `definition.decoder.active_vocabulary()`.
    pub(super) target_readout_vocabulary: Option<u64>,
    /// Optional draft-wide input-basis rotation (`DraftDefinition::input_basis`).
    pub(super) draft_input_basis: Option<magnitude_family_contracts::InputBasis>,
    /// O(1) role lookup over `target`, `head`, and `vision` in `weights()`
    /// order; rebuilt whenever those vectors change shape or roles.
    role_index: FxHashMap<WeightRole, WeightSlot>,
    /// O(1) lookup from `WeightRole` to index in `bank.tables`.
    bank_table_index: FxHashMap<WeightRole, usize>,
}

/// Whether a readout scope's weights are planned with the head component's.
fn head_component_scope(scope: WeightScope) -> Result<bool, String> {
    match scope {
        WeightScope::Target => Ok(false),
        WeightScope::HeadBlock(_) | WeightScope::Draft => Ok(true),
        _ => Err("qualified readout representation has an unsupported scope".into()),
    }
}

impl ModelLoadPlan {
    #[cfg(test)]
    pub(super) fn for_bank_test(target: Vec<WeightPlan>, bank: super::ExpertBankPlan) -> Self {
        let mut plan = Self {
            target,
            head: None,
            vision: None,
            host_tables: Vec::new(),
            readout_candidates: Vec::new(),
            readout_choices: Vec::new(),
            unplaced_output: Vec::new(),
            streamed_embedding: None,
            bank: Some(bank),
            record_ports: None,
            recorded_routes: false,
            decode_rows: magnitude_kernels::constants::VERIFY_ROWS,
            head_steps: 1,
            prefill_submission: crate::programs::graph::PrefillSubmission::Graphed,
            parks_drafter_for_prefill: false,
            target_readout_vocabulary: None,
            draft_input_basis: None,
            role_index: FxHashMap::default(),
            bank_table_index: FxHashMap::default(),
        };
        plan.rebuild_role_index();
        plan.rebuild_bank_table_index();
        plan
    }

    pub(crate) fn residual_conditioning(&self) -> Option<u64> {
        self.head.as_ref().and_then(|head| head.residual_conditioning)
    }

    /// Record the rank-local target readout vocabulary width (`RankReadoutVocab::vocab_len`)
    /// for a sharded rank (`P >= 2`). Drafter preparation and graph sealing continue
    /// to use `definition.decoder.active_vocabulary()`.
    pub fn with_target_readout_vocabulary(mut self, vocab_len: u64) -> Self {
        self.target_readout_vocabulary = (vocab_len > 0).then_some(vocab_len);
        self
    }

    /// The vocabulary width of the target's readout and token selection:
    /// this rank's sharded readout slice when set, otherwise the model's
    /// full active vocabulary.
    pub fn target_readout_vocabulary(
        &self,
        decoder: &magnitude_family_contracts::Decoder,
    ) -> u64 {
        self.target_readout_vocabulary
            .unwrap_or_else(|| decoder.active_vocabulary())
    }

    /// Derive rank `rank`'s sharded [`ModelLoadPlan`] from `shard_plan` by
    /// applying [`WeightPlan::sliced`] to every column-parallel, row-parallel,
    /// and vocab-sharded weight on this rank, dropping drafter weights on
    /// non-owning ranks, and rebuilding the role index.
    ///
    /// When `shard_plan.is_single()` (`P == 1`), returns `Ok(self.clone())`
    /// untouched.
    pub fn sliced_for_rank(
        &self,
        shard_plan: &crate::mesh::MeshShardPlan,
        rank: usize,
        resolve_encoding: &dyn Fn(&WeightPlan) -> Result<(Encoding, Option<Grid>), PlanError>,
    ) -> Result<Self, PlanError> {
        if shard_plan.is_single() {
            return Ok(self.clone());
        }
        let emb_name = self
            .target
            .iter()
            .find(|w| w.role.kind == WeightKind::Embedding)
            .map(|w| w.descriptor.name.as_str());
        // A rank-0 drafter without its own `Output` weight (separate draft
        // sharing `Target::Output` or embedded MTP) runs unsharded over the
        // full active vocabulary on rank 0, so rank 0 keeps full
        // `Target::Output` (and progressive planes if any) while rank 0's
        // target readout takes a zero-copy leading slice via `RankReadoutVocab`.
        let rank_drafter_shares_target_output = rank == 0
            && self.head.as_ref().is_some_and(|head| {
                !head.weights.iter().any(|w| w.role.kind == WeightKind::Output)
            });

        let mut sliced_target = Vec::with_capacity(self.target.len());
        for weight in &self.target {
            let Some(mut slice) = shard_plan.weight_slice_for_shape(weight.role, rank, &weight.shape)
            else {
                continue;
            };
            // Banked (streamed EP) experts keep full intermediate width on each
            // rank so static disjoint EP owns disjoint full-width expert records.
            if matches!(weight.holding, Holding::Banked { .. })
                && matches!(
                    weight.role.kind,
                    WeightKind::ExpertGate | WeightKind::ExpertUp | WeightKind::ExpertDown
                )
            {
                slice = crate::mesh::AxisSlice::Full;
            }
            // Tied embedding / LM-head shares the full TokenEmbedding tensor
            // on every rank so ResidencyStore lookup by descriptor never collides.
            // Rank-0 drafters sharing `Target::Output` likewise need the full
            // vocabulary rows on rank 0 while ranks 1..P stay row-sliced.
            if (weight.role.kind == WeightKind::Output
                && (rank_drafter_shares_target_output
                    || emb_name.is_some_and(|name| name == weight.descriptor.name)))
                || (matches!(weight.role.kind, WeightKind::OutputPlane(_))
                    && rank_drafter_shares_target_output)
            {
                slice = crate::mesh::AxisSlice::Full;
            }
            if slice.is_full() {
                sliced_target.push(weight.clone());
            } else {
                let (encoding, grid) = resolve_encoding(weight)?;
                sliced_target.push(weight.sliced(slice, encoding, grid)?);
            }
        }
        let mut plan = self.clone();
        plan.target = sliced_target;
        // Sharded mesh readout uses packed output weights (`finalize_readout`
        // is never invoked on `P >= 2`), so drop progressive readout candidates.
        plan.readout_candidates.clear();
        if rank > 0 {
            plan.head = None;
            plan.vision = None;
        }
        plan.rebuild_role_index();
        plan.rebuild_bank_table_index();
        Ok(plan)
    }

    pub fn host_tables(&self) -> &[HostTablePlan] {
        &self.host_tables
    }

    /// The host tables' claim in the system-RAM domain: each is streamed,
    /// and claims its row cache, its slots and the buffer a step assembles
    /// its rows in.
    pub fn host_table_bytes(&self) -> Result<u64, String> {
        self.host_tables.iter().try_fold(0u64, |total, table| {
            (table.bytes / table.shape[0])
                .checked_mul(
                    crate::streamed_table::cached_rows(table.shape[0])
                        .checked_add(table.step_rows)
                        .ok_or_else(|| "host table bytes overflow".to_owned())?,
                )
                .and_then(|bytes| total.checked_add(bytes))
                .ok_or_else(|| "host table bytes overflow".to_owned())
        })
    }

    /// The stored bytes of the rows of the load's tables read by row that
    /// no slot holds: each streamed table's rows beyond its slots
    /// ([`WeightPlan::unheld_bytes`]) and each host table's beyond its row
    /// cache. None of a load that holds every table whole.
    pub fn unheld_table_bytes(&self) -> Result<u64, String> {
        let overflow = || "unheld table bytes overflow".to_owned();
        let mut streamed = 0u64;
        visit_weight_storages(self, |_, weight| {
            streamed = streamed
                .checked_add(weight.unheld_bytes()?)
                .ok_or_else(overflow)?;
            Ok(())
        })?;
        self.host_tables.iter().try_fold(streamed, |total, table| {
            let rows = table.shape[0];
            representation_bytes(table.source, &[1, table.columns()])?
                .checked_mul(rows - crate::streamed_table::cached_rows(rows))
                .and_then(|bytes| total.checked_add(bytes))
                .ok_or_else(overflow)
        })
    }

    /// Expected uncached SSD lookup time per decode/verify launch of `rows`
    /// rows when OS RAM cannot cache the unheld rows of streamed lookup tables
    /// (`ModelPlacement::lookup_disk_bytes > 0`):
    ///
    /// - Each `Operator::NGramInput` sublayer backed by an unheld `StoredTable`
    ///   (`TableFill::Stored`, opened with `CachePolicy::Uncached`) hashes
    ///   `context * heads_per_order` rows per decode token and waits at its
    ///   timeline gate for a batched `read_rows` SSD round trip.
    /// - Each streamed device embedding table (`TableFill::Imported`) and
    ///   streamed host table (`host_tables`) looks up 1 row per decode token.
    ///
    /// Each uncached random read transfers at least one `seismic_io::ALIGNMENT`
    /// (4 KiB) SSD page; each table site with expected misses pays its SSD
    /// latency (`missed.min(1.0) * read.latency_seconds()`) plus page-aligned
    /// transfer time (`missed * page_bytes * read.seconds_per_byte()`).
    pub fn lookup_disk_step_seconds(
        &self,
        definition: &ModelDefinition,
        read: magnitude_cost_model::ReadLine,
        rows: u64,
    ) -> f64 {
        if rows == 0 {
            return 0.0;
        }
        let rows_f = rows as f64;
        let page_min = seismic_io::ALIGNMENT;
        let site_seconds = |missed: f64, row_bytes: u64| -> f64 {
            if !missed.is_finite() || missed <= 0.0 {
                return 0.0;
            }
            let page_bytes = row_bytes.max(page_min) as f64;
            missed.min(1.0) * read.latency_seconds() + missed * page_bytes * read.seconds_per_byte()
        };
        let mut total = 0.0;
        // 1. N-gram `StoredTable` (`TableFill::Stored`) sublayers.
        for (_, sublayer) in definition.decoder.sublayers() {
            let magnitude_family_contracts::Operator::NGramInput(ngram) = &sublayer.op else {
                continue;
            };
            let Some(weight) = self.target.iter().find(|w| {
                w.role.kind == WeightKind::NGramTable
                    && w.descriptor.name == ngram.table.name
                    && matches!(w.streamed(), Some(StreamedRows { fill: TableFill::Stored, .. }))
            }) else {
                continue;
            };
            let Some(streamed) = weight.streamed() else {
                continue;
            };
            let table_rows = streamed.table_rows;
            let held = weight.table_slots().min(table_rows);
            if table_rows <= held || table_rows == 0 {
                continue;
            }
            let unheld_share = (table_rows - held) as f64 / table_rows as f64;
            let rows_per_token = ngram.hash.context.saturating_mul(ngram.hash.heads_per_order);
            let missed = rows_f * rows_per_token as f64 * unheld_share;
            let row_bytes = representation_bytes(weight.upload, &[1, weight.table_width()]).unwrap_or(0);
            total += site_seconds(missed, row_bytes);
        }
        // 2. Streamed device embedding tables (`TableFill::Imported`).
        for weight in &self.target {
            let Some(StreamedRows { fill: TableFill::Imported(_), table_rows, landing_rows, .. }) =
                weight.streamed()
            else {
                continue;
            };
            let held = weight.table_slots().saturating_sub(landing_rows).min(table_rows);
            if table_rows <= held || table_rows == 0 {
                continue;
            }
            let unheld_share = (table_rows - held) as f64 / table_rows as f64;
            let row_bytes = representation_bytes(weight.source, &[1, weight.table_width()]).unwrap_or(0);
            total += site_seconds(rows_f * unheld_share, row_bytes);
        }
        // 3. Streamed host embedding tables (`host_tables`).
        for table in &self.host_tables {
            let table_rows = table.shape[0];
            let held = crate::streamed_table::cached_rows(table_rows);
            if table_rows <= held || table_rows == 0 {
                continue;
            }
            let unheld_share = (table_rows - held) as f64 / table_rows as f64;
            let row_bytes = representation_bytes(table.source, &[1, table.columns()]).unwrap_or(0);
            total += site_seconds(rows_f * unheld_share, row_bytes);
        }
        total
    }

    /// Physical weight demand by component, with tied storage owned by its
    /// first component, exactly as the resident byte total.
    pub fn weight_demands(&self) -> Result<[ClaimDemand; 3], String> {
        weight_demands_by_component(self)
    }

    /// The expert bank of a load that streams its routed experts.
    pub fn expert_bank(&self) -> Option<&super::ExpertBankPlan> {
        self.bank.as_ref()
    }

    /// Whether any separate-draft routed layer streams its experts through the
    /// expert bank (`WeightScope::DraftSublayer`), matching
    /// [`crate::DraftProgramPlan::has_bank`].
    pub fn draft_has_bank(&self) -> bool {
        self.bank.as_ref().is_some_and(|bank| {
            bank.layers()
                .iter()
                .any(|layer| matches!(layer.scope, WeightScope::DraftSublayer(_)))
        })
    }

    /// Whether any embedded causal head routed layer streams its experts
    /// through the expert bank (`WeightScope::HeadSublayer`), matching
    /// [`crate::HeadProgramPlan::has_bank`].
    pub fn head_has_bank(&self) -> bool {
        self.bank.as_ref().is_some_and(|bank| {
            bank.layers()
                .iter()
                .any(|layer| matches!(layer.scope, WeightScope::HeadSublayer(_)))
        })
    }

    /// The plan of the load's components other than its target, which hold
    /// no routed experts: without the expert bank.
    pub fn without_expert_bank(mut self) -> Self {
        self.bank = None;
        self.bank_table_index.clear();
        self
    }

    /// The launches one merged-expert prompt pass of the load covers: its
    /// bank's settled pass, or a whole chain's where its experts are held
    /// whole.
    pub fn pass(&self, limits: super::ResourceLimits) -> crate::PassLaunches {
        self.bank.as_ref().map_or(crate::PassLaunches::whole_chain(limits), |bank| bank.pass)
    }

    /// Whether prefill-only `Stage::Once(_)` graphs submit directly without
    /// recording per-slot device graph executables (`ExpertBankPlan::direct_prefill_once`).
    pub fn direct_prefill_once(&self) -> bool {
        self.bank.as_ref().is_some_and(|bank| bank.direct_prefill_once)
    }

    /// Chunk divisor (`1`, `2`, or `4`) for CUDA `routed_experts` /
    /// `routed_experts_up` intermediate scratch (`ExpertBankPlan::pass_chunk_div`).
    pub fn pass_chunk_div(&self) -> u64 {
        self.bank.as_ref().map_or(1, |bank| bank.pass_chunk_div.max(1))
    }

    /// Whether `merged.experts` is placed in host-mapped shared memory
    /// (`ExpertBankPlan::pass_experts_shared`).
    pub fn pass_experts_shared(&self) -> bool {
        self.bank.as_ref().is_some_and(|bank| bank.pass_experts_shared)
    }

    /// Every weight byte the load holds, wherever it lies (what a weight
    /// cap bounds): each component's, the expert bank's, and its host
    /// tier's slots. The tier's landing reserve (the tier at no slots) is
    /// staging, as the import's is, and counts none.
    pub fn weight_bytes(&self) -> Result<u64, String> {
        let total = |demand: ClaimDemand| {
            demand
                .device
                .checked_add(demand.upload)?
                .checked_add(demand.shared)
        };
        let overflow = || "resident weight byte count overflow".to_owned();
        let [target, head, vision] = self.weight_demands()?;
        [target, head, vision]
            .into_iter()
            .try_fold(self.host_tier_bytes()?, |acc, demand| {
                acc.checked_add(total(demand)?)
            })
            .ok_or_else(overflow)
    }

    /// Weight bytes held in the device's own memory store (what device room
    /// and [`crate::WeightBound::Room`] bound). On a split discrete GPU
    /// (`split_host = true`, i.e. `HostTier::Linked`), host-mapped `shared`
    /// and `upload` allocations live in host RAM rather than device VRAM, so
    /// only `demand.device` consumes device room; on unified memory, all three
    /// share the unified store.
    pub fn device_weight_bytes(&self, split_host: bool) -> Result<u64, String> {
        let overflow = || "resident device weight byte count overflow".to_owned();
        let [target, head, vision] = self.weight_demands()?;
        [target, head, vision]
            .into_iter()
            .try_fold(0u64, |acc, demand| {
                let bytes = if split_host {
                    demand.device
                } else {
                    demand
                        .device
                        .checked_add(demand.upload)?
                        .checked_add(demand.shared)?
                };
                acc.checked_add(bytes)
            })
            .ok_or_else(overflow)
    }

    /// The model's weights as its files store them, by where the load holds
    /// them as it runs ([`WeightPlacement`]).
    pub fn weight_placement(&self) -> Result<WeightPlacement, String> {
        let overflow = || "weight placement bytes overflow".to_owned();
        // Each stored extent once, however many roles, looped visits, or
        // representations the load gives it (a tied embedding is a table and a
        // head), and each row range of a stored tensor as its own extent: a
        // fused tensor bound as slices (Gemma 4's gate‖up experts, each a half
        // of `ffn_gate_up_exps`) is every slice's bytes, as the bank's records
        // and the uploads charge them, not its first slice's alone.
        let capacity = self.target.len()
            + self.head().map_or(0, <[WeightPlan]>::len)
            + self.vision.as_ref().map_or(0, Vec::len)
            + self.host_tables.len();
        let mut counted = fx_set_with_capacity::<(ArtifactComponent, StoredExtent<'_>)>(capacity);
        let mut stored = 0u64;
        let weights = [self.target.as_slice(), self.head().unwrap_or_default(), self.vision.as_deref().unwrap_or_default()];
        for weight in weights.into_iter().flatten() {
            if record_stored_extent(&mut counted, weight.component, &weight.descriptor) {
                let bytes = weight.stored_extent_bytes()?;
                stored = stored.checked_add(bytes).ok_or_else(overflow)?;
            }
        }
        let host = self.bank.as_ref().map_or(Ok(0), super::ExpertBankPlan::host_only_bytes)?;
        for table in &self.host_tables {
            if record_stored_extent(&mut counted, table.component, &table.descriptor) {
                let rows = table.shape[0];
                stored = representation_bytes(table.source, &[rows, table.columns()])?.checked_add(stored).ok_or_else(overflow)?;
            }
        }
        let streamed = self.bank.as_ref().map_or(Ok(0), super::ExpertBankPlan::unheld_bytes)?;
        let tables = self.unheld_table_bytes()?;
        let held = [host, streamed, tables]
            .into_iter()
            .try_fold(stored, u64::checked_sub)
            .ok_or("a plan's tiers hold more than its weights")?;
        Ok(WeightPlacement { held, host, streamed, tables })
    }

    /// The host tier's slots beyond its landing reserve; none without a
    /// tier.
    pub fn host_tier_bytes(&self) -> Result<u64, String> {

        let Some(bank) = self.bank.as_ref().filter(|bank| bank.host_ceiling().is_some()) else {
            return Ok(0);
        };
        bank.host_charge(bank.host_slots)?
            .checked_sub(bank.host_charge(0)?)
            .ok_or_else(|| "a host tier charges less at its slots than at none".to_owned())
    }

    /// What a weight cap bounds ([`Self::weight_bytes`]), by the owner of
    /// each byte: each component's weights beside the expert bank, the
    /// bank's parts ([`super::ExpertBankPlan::charges`]), then its host
    /// tier's slots; their sum is the weight bytes.
    pub fn weight_owners(&self) -> Result<Vec<(&'static str, u64)>, String> {
        // A component's weight byte: the host tier's are counted apart.
        let total = |demand: ClaimDemand| {
            demand.device.checked_add(demand.upload)?.checked_add(demand.shared)
        };
        let overflow = || "resident weight byte count overflow".to_owned();
        let [target, head, vision] = self.weight_demands()?;
        let bank = match &self.bank {
            Some(bank) => bank.charges()?.into_iter().map(|(owner, demand)| Some((owner, total(demand)?))).collect::<Option<Vec<_>>>().ok_or_else(overflow)?,
            None => Vec::new(),
        };
        let banked = bank.iter().map(|&(_, bytes)| bytes).sum::<u64>();
        let target = total(target).ok_or_else(overflow)?.checked_sub(banked).ok_or("the bank charges more than the target's weights")?;
        let mut owners = vec![
            ("target weights beside the bank", target),
            ("head weights", total(head).ok_or_else(overflow)?),
            ("vision weights", total(vision).ok_or_else(overflow)?),
        ];
        owners.extend(bank);
        owners.push(("host tier slots", self.host_tier_bytes()?));
        Ok(owners)
    }

    /// The most of one target weight's import the host holds at once. A
    /// weight uploaded as stored never lies on the host whole: its upload
    /// is the device's (or a view of the mapped artifact), written through
    /// a block. A weight the host prepares (transformed or dequantized) or
    /// places itself (a progressive plane) is held on the host in its
    /// upload representation before it is written. Imports are serialized,
    /// so the peak is the largest such weight.
    pub fn host_staging_peak_bytes(&self) -> u64 {
        self.target
            .iter()
            .filter(|weight| weight.host_prepared() || weight.placed_on_host())
            .map(|weight| weight.source_bytes)
            .max()
            .unwrap_or(0)
    }

    /// What the load holds in host RAM at its most, by what holds it, given
    /// the host bytes of its sealed graphs' plans and of their bound
    /// instances.
    pub fn host_peak(&self, sealed_graphs: u64, bound_graphs: u64) -> Result<HostPeak, String> {
        Ok(HostPeak {
            tables: self.host_table_bytes()?,
            staging: self.host_staging_peak_bytes(),
            sealed_graphs,
            bound_graphs,
        })
    }

    /// Admission for the same bounded source batches that residency imports.
    pub(crate) fn imports(&self) -> super::ImportPlan {
        super::ImportPlan::new(self.weights())
    }

    /// Target import schedule: front-loaded outlier weights (imported one by
    /// one before the sequential pass) and the resulting tail batch bound.
    pub fn target_import_plan(&self) -> super::ImportPlan {
        super::ImportPlan::staged(self.target.iter(), |weight| {
            self.weight_storage_demand(weight)
                .map_or(weight.resident_bytes, |demand| demand.device)
        })
    }

    /// Whole-device target weights scheduled for one-by-one front import by
    /// [`Self::target_import_plan`], in front-load order.
    pub fn target_front_weights(&self) -> Result<Vec<&WeightPlan>, String> {
        let plan = self.target_import_plan();
        plan.front()
            .iter()
            .map(|storage_id| {
                self.target
                    .iter()
                    .find(|w| {
                        super::ImportPlan::is_front_candidate(w)
                            && w.storage_identity() == *storage_id
                    })
                    .ok_or_else(|| "front import weight missing from target load plan".to_owned())
            })
            .collect()
    }

    /// Peak device upload memory above total target resident weights while the
    /// target component is imported through [`Self::target_import_plan`].
    pub fn target_upload_peak_bytes(&self) -> u64 {
        self.target_import_plan().device_overhead_bytes()
    }

    /// Largest single target weight upload source (host staging peak and
    /// single-allocation ceiling while importing [`ImportPlan::front`]).
    pub fn target_staging_peak_bytes(&self) -> u64 {
        self.target_import_plan().peak_bytes()
    }

    /// The target's weights as its import claims them, held for the load:
    /// each target weight allocation in the storage it lies in (excluding
    /// the records pools' absent granules, which `LoadPools::open_at` claims
    /// and allocates separately as `CommittedKind::Absent`), and a linked
    /// host tier backed to its load-time slots past the floor its layout
    /// commits (`ExpertBank::back_host`), which backs after the import
    /// ([`Self::host_tier_bytes`]).
    pub fn target_weight_demand(&self) -> Result<ClaimDemand, String> {
        let mut weights = self.weight_demands()?[0];
        if let Some(bank) = &self.bank {
            let absent = bank.absent_demand();
            weights.device = weights
                .device
                .checked_sub(absent.device)
                .ok_or("target import demand underflows bank absent granule")?;
            weights.host = weights
                .host
                .checked_sub(absent.host)
                .ok_or("target import demand underflows host absent granule")?;
        }
        Ok(ClaimDemand { host: weights.host.checked_add(self.host_tier_bytes()?).ok_or("target import demand overflows")?, ..weights })
    }

    /// The drafter head's weights as its import claims them, each allocation
    /// in the storage it lies in (`device` for `Contract::DeviceOnly` weights
    /// and streamed table slots/staging; `shared` for `Contract::Shared` /
    /// `Contract::Words` streamed table directories, landing staging, and
    /// notices).
    pub fn head_weight_demand(&self) -> Result<ClaimDemand, String> {
        Ok(self.weight_demands()?[1])
    }

    /// The vision component's weights as its import claims them, each
    /// allocation in the storage it lies in.
    pub fn vision_weight_demand(&self) -> Result<ClaimDemand, String> {
        Ok(self.weight_demands()?[2])
    }

    /// The non-banked target weights imported by `load_target_without_bank`
    /// while the transient `upload_window` is held: excludes the expert bank's
    /// `storage_demand()` (minus absent granules) and `host_tier_bytes()`, both
    /// of which are claimed and allocated only after `release_upload()` in
    /// `claim_bank_growth` / `open_target_bank`.
    pub fn target_weight_demand_without_bank(&self) -> Result<ClaimDemand, String> {
        let full = self.target_weight_demand()?;
        let Some(bank) = &self.bank else {
            return Ok(full);
        };
        let bank_demand = bank.storage_demand()?;
        let absent = bank.absent_demand();
        let bank_net = ClaimDemand {
            device: bank_demand
                .device
                .checked_sub(absent.device)
                .ok_or("bank demand underflows absent device granule")?,
            host: bank_demand
                .host
                .checked_sub(absent.host)
                .ok_or("bank demand underflows absent host granule")?,
            ..bank_demand
        };
        let host_tier = ClaimDemand { host: self.host_tier_bytes()?, ..ClaimDemand::default() };
        full.checked_minus(bank_net)
            .and_then(|demand| demand.checked_minus(host_tier))
            .ok_or_else(|| "target non-bank weight demand underflows".to_owned())
    }

    /// The target tail pass's upload window: device storage staged through
    /// host RAM, held while non-front target weights import sequentially.
    pub fn target_upload_demand(&self) -> Result<ClaimDemand, String> {
        let upload = self.target_import_plan().tail_bytes();
        Ok(ClaimDemand { device: upload, staged: upload, ..ClaimDemand::default() })
    }

    /// The drafter head's weights its import brings onto the device: those
    /// whose physical storage is already imported with the target, which
    /// `load_head` reuses without allocating an upload buffer, are left out.
    fn head_imported_weights(&self) -> impl Iterator<Item = &WeightPlan> {
        let target_storage: FxHashSet<_> = self
            .target
            .iter()
            .map(WeightPlan::storage_identity)
            .collect();
        self.head()
            .into_iter()
            .flatten()
            .filter(move |weight| !target_storage.contains(&weight.storage_identity()))
    }

    /// Drafter head import schedule, staged as the target's is
    /// ([`Self::target_import_plan`]): the largest weights one by one, then
    /// the rest under the tighter tail bound.
    pub fn head_import_plan(&self) -> super::ImportPlan {
        super::ImportPlan::staged(self.head_imported_weights(), |weight| {
            self.weight_storage_demand(weight)
                .map_or(weight.resident_bytes, |demand| demand.device)
        })
    }

    /// Whole-device drafter head weights scheduled for one-by-one front import
    /// by [`Self::head_import_plan`], in front-load order.
    pub fn head_front_weights(&self) -> Result<Vec<&WeightPlan>, String> {
        self.head_import_plan()
            .front()
            .iter()
            .map(|storage_id| {
                self.head_imported_weights()
                    .find(|w| {
                        super::ImportPlan::is_front_candidate(w)
                            && w.storage_identity() == *storage_id
                    })
                    .ok_or_else(|| "front import weight missing from head load plan".to_owned())
            })
            .collect()
    }

    /// Peak upload allocation while importing the drafter head at startup
    /// (excluding weights whose physical storage is already imported with the
    /// target, which `load_head` reuses without allocating an upload buffer).
    pub fn head_upload_peak_bytes(&self) -> u64 {
        super::ImportPlan::new(self.head_imported_weights()).peak_bytes()
    }

    /// Peak upload allocation while importing the lazy vision encoder
    /// (excluding weights whose physical storage is already imported with the
    /// target).
    pub fn vision_upload_peak_bytes(&self) -> u64 {
        let target_storage: FxHashSet<_> = self
            .target
            .iter()
            .map(WeightPlan::storage_identity)
            .collect();
        super::ImportPlan::new(
            self.vision
                .iter()
                .flatten()
                .filter(|weight| !target_storage.contains(&weight.storage_identity())),
        )
        .peak_bytes()
    }
}

/// The elements of a tensor of `extents`; `None` beyond `u64`.
pub(crate) fn elements(extents: &[u64]) -> Option<u64> {
    extents
        .iter()
        .try_fold(1u64, |count, extent| count.checked_mul(*extent))
}

/// Each component's weight bytes in the device's allocation domain: all its
/// storage but a linked host tier's records, which lie in host storage.
pub(super) fn weight_bytes_by_component(load: &ModelLoadPlan) -> Result<[u64; 3], String> {
    let [target, head, vision] = load.weight_demands()?;
    let bytes = |demand: ClaimDemand| {
        demand
            .checked_bytes()
            .and_then(|bytes| bytes.checked_sub(demand.host))
            .ok_or_else(|| "resident weight byte count overflow".to_owned())
    };
    Ok([bytes(target)?, bytes(head)?, bytes(vision)?])
}

/// Visit each weight of `load` whose storage it holds, once (tied roles share
/// one storage, `WeightPlan::storage_identity`), with its component's index
/// (target, head, vision), in the order the load imports them.
fn visit_weight_storages(
    load: &ModelLoadPlan,
    mut visit: impl FnMut(usize, &WeightPlan) -> Result<(), String>,
) -> Result<(), String> {
    let capacity = load.target.len()
        + load.head().map_or(0, <[WeightPlan]>::len)
        + load.vision.as_ref().map_or(0, Vec::len);
    // Map each distinct `ArtifactComponent` (at most 3 in a load) to a small
    // integer so `seen` does not hash or store 32-byte identities per weight.
    let mut fixed_components: [Option<ArtifactComponent>; 4] = [None; 4];
    let mut extra_components: Vec<ArtifactComponent> = Vec::new();
    let mut component_id = |component: ArtifactComponent| -> u32 {
        for (i, slot) in fixed_components.iter_mut().enumerate() {
            match *slot {
                Some(existing) if existing == component => return i as u32,
                None => {
                    *slot = Some(component);
                    return i as u32;
                }
                _ => {}
            }
        }
        if let Some(pos) = extra_components.iter().position(|&c| c == component) {
            return (4 + pos) as u32;
        }
        extra_components.push(component);
        (4 + extra_components.len() - 1) as u32
    };
    let mut seen: FxHashMap<(u32, &str, &[ImportTransform], Element), &WeightPlan> =
        fx_map_with_capacity(capacity);
    for (index, weights) in [
        load.target.as_slice(),
        load.head().unwrap_or_default(),
        load.vision.as_deref().unwrap_or_default(),
    ]
    .into_iter()
    .enumerate()
    {
        for weight in weights {
            let key = (
                component_id(weight.component),
                weight.descriptor.name.as_str(),
                weight.descriptor.transforms.as_slice(),
                weight.resident,
            );
            match seen.entry(key) {
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(weight);
                    visit(index, weight)?;
                }
                std::collections::hash_map::Entry::Occupied(entry) => {
                    let prev = *entry.get();
                    if prev.upload != weight.upload
                        || prev.shape != weight.shape
                        || prev.source_bytes != weight.source_bytes
                        || prev.resident_bytes != weight.resident_bytes
                        || prev.scale != weight.scale
                    {
                        return Err("tied weight roles disagree on their physical storage".into());
                    }
                }
            }
        }
    }
    Ok(())
}

fn weight_demands_by_component(load: &ModelLoadPlan) -> Result<[ClaimDemand; 3], String> {
    let mut demands = [ClaimDemand::default(); 3];
    visit_weight_storages(load, |index, weight| {
        let demand = if weight.banked().is_some() {
            // The bank's `storage_demand()` is the single owner of all banked
            // expert records, lent allocations, and scales; retain only any
            // per-weight device metadata (packing bound / record table).
            let full = load.weight_storage_demand(weight)?;
            let scale = weight.scale.as_ref().map_or(0, |scale| scale.resident_bytes);
            let device = full
                .device
                .checked_sub(weight.resident_bytes)
                .and_then(|d| d.checked_sub(scale))
                .ok_or("banked weight device metadata underflows")?;
            ClaimDemand { device, ..ClaimDemand::default() }
        } else if load.bank_table(weight).is_some() {
            // The bank's `storage_demand()` owns every banked table's pooled
            // records (`tables_charge`); retain its host-shared directory and
            // slot address table.
            let full = load.weight_storage_demand(weight)?;
            ClaimDemand { shared: full.shared, ..ClaimDemand::default() }
        } else {
            load.weight_storage_demand(weight)?
        };
        demands[index] = demands[index]
            .checked_plus(demand)
            .ok_or("resident weight byte count overflow")?;
        Ok(())
    })?;
    if let Some(bank) = &load.bank {
        demands[0] = demands[0]
            .checked_plus(bank.storage_demand()?)
            .ok_or("resident weight byte count overflow")?;
    }
    Ok(demands)
}

impl ModelLoadPlan {
    pub fn target(&self) -> &[WeightPlan] {
        &self.target
    }

    pub fn head(&self) -> Option<&[WeightPlan]> {
        self.head.as_ref().map(|head| head.weights.as_slice())
    }

    /// Whether target steps carry a per-row media mask (`LaunchControl::MediaMask`):
    /// true iff the load has a vision component and the target uses either
    /// media-row router selection biases (`Router::media_bias`) or blocking
    /// n-gram media rules (`NGramMedia::Blocking`).
    pub(crate) fn has_media_mask(&self, decoder: &magnitude_family_contracts::Decoder) -> bool {
        if self.vision.is_none() {
            return false;
        }
        decoder.blocks.iter().any(|block| {
            block.sublayers.iter().any(|sublayer| match &sublayer.op {
                magnitude_family_contracts::Operator::RoutedFfn(routed) => {
                    routed.router.media_bias.is_some()
                }
                magnitude_family_contracts::Operator::NGramInput(ngram) => {
                    ngram.hash.media == magnitude_family_contracts::NGramMedia::Blocking
                }
                magnitude_family_contracts::Operator::Parallel(branches) => branches.iter().any(
                    |branch| matches!(&branch.op, magnitude_family_contracts::Operator::RoutedFfn(routed) if routed.router.media_bias.is_some()),
                ),
                _ => false,
            })
        })
    }

    pub fn vision(&self) -> Option<&[WeightPlan]> {
        self.vision.as_deref()
    }

    pub(super) fn rebuild_role_index(&mut self) {
        let capacity = self.target.len()
            + self.head().map_or(0, <[WeightPlan]>::len)
            + self.vision.as_ref().map_or(0, Vec::len);
        let mut index = fx_map_with_capacity(capacity);
        for (i, weight) in self.target.iter().enumerate() {
            index.entry(weight.role).or_insert(WeightSlot::Target(i));
        }
        if let Some(head) = self.head() {
            for (i, weight) in head.iter().enumerate() {
                index.entry(weight.role).or_insert(WeightSlot::Head(i));
            }
        }
        if let Some(vision) = &self.vision {
            for (i, weight) in vision.iter().enumerate() {
                index.entry(weight.role).or_insert(WeightSlot::Vision(i));
            }
        }
        self.role_index = index;
    }

    pub(super) fn rebuild_bank_table_index(&mut self) {
        self.bank_table_index.clear();
        if let Some(bank) = &self.bank {
            self.bank_table_index.reserve(bank.tables.len());
            for (i, table) in bank.tables.iter().enumerate() {
                for role in table.roles() {
                    self.bank_table_index.entry(role).or_insert(i);
                }
            }
        }
    }

    /// The placed weight of `role`, matching the first-match order of
    /// [`Self::weights`].
    pub fn weight_by_role(&self, role: WeightRole) -> Option<&WeightPlan> {
        match *self.role_index.get(&role)? {
            WeightSlot::Target(index) => self.target.get(index),
            WeightSlot::Head(index) => self.head()?.get(index),
            WeightSlot::Vision(index) => self.vision.as_deref()?.get(index),
        }
    }

    /// The placed target weight of `role`.
    pub(super) fn target_weight(&self, role: WeightRole) -> Option<&WeightPlan> {
        match *self.role_index.get(&role)? {
            WeightSlot::Target(index) => self.target.get(index),
            WeightSlot::Head(_) | WeightSlot::Vision(_) => None,
        }
    }

    /// Mutable access to the placed target weight of `role`.
    pub(super) fn target_weight_mut(&mut self, role: WeightRole) -> Option<&mut WeightPlan> {
        match *self.role_index.get(&role)? {
            WeightSlot::Target(index) => self.target.get_mut(index),
            WeightSlot::Head(_) | WeightSlot::Vision(_) => None,
        }
    }

    /// The placed head weight of `role`.
    pub(super) fn head_weight(&self, role: WeightRole) -> Option<&WeightPlan> {
        match *self.role_index.get(&role)? {
            WeightSlot::Head(index) => self.head()?.get(index),
            WeightSlot::Target(_) | WeightSlot::Vision(_) => None,
        }
    }

    /// Mutable access to the placed head weight of `role`.
    pub(super) fn head_weight_mut(&mut self, role: WeightRole) -> Option<&mut WeightPlan> {
        match *self.role_index.get(&role)? {
            WeightSlot::Head(index) => self.head.as_mut()?.weights.get_mut(index),
            WeightSlot::Target(_) | WeightSlot::Vision(_) => None,
        }
    }

    #[cfg(test)]
    pub(crate) fn from_vision(vision: Vec<WeightPlan>) -> Self {
        let mut load = Self {
            target: Vec::new(),
            head: None,
            vision: Some(vision),
            host_tables: Vec::new(),
            readout_candidates: Vec::new(),
            readout_choices: Vec::new(),
            unplaced_output: Vec::new(),
            streamed_embedding: None,
            bank: None,
            record_ports: None,
            recorded_routes: false,
            decode_rows: magnitude_kernels::constants::VERIFY_ROWS,
            head_steps: 1,
            prefill_submission: crate::programs::graph::PrefillSubmission::Graphed,
            parks_drafter_for_prefill: false,
            target_readout_vocabulary: None,
            draft_input_basis: None,
            role_index: fx_map(),
            bank_table_index: fx_map(),
        };
        load.rebuild_role_index();
        load
    }

    /// The separate draft's fusion, where the target's features are its
    /// fused taps (the fusion planned with the target, and no residual
    /// conditioning): publishing them costs a step the fusion and the
    /// tapped blocks' writes, where an MTP head's feature is the step's own
    /// output row.
    pub(crate) fn draft_fusion(&self) -> Option<&WeightPlan> {
        let role = WeightRole { scope: WeightScope::Draft, kind: WeightKind::DraftFusion };
        let norm_role = WeightRole { scope: WeightScope::Draft, kind: WeightKind::DraftFusionNorm };
        let hidden = self.target_weight(norm_role).and_then(|n| n.shape.first().copied());
        // Only `DraftFusion::Linear` (`[hidden, taps * hidden]`) fuses taps
        // via target-side `project_rows`; `DraftFusion::SoftmaxMix` (`[outputs, taps]`)
        // is fused inside `BoundRnnDraft`.
        self.residual_conditioning()
            .is_none()
            .then(|| self.target_weight(role))
            .flatten()
            .filter(|w| hidden.is_none_or(|h| w.shape.first().copied() == Some(h)))
    }

    /// Active input-basis rotation for the target-side `DraftFusion::Linear`
    /// projection (`fc.weight`), gated strictly on `fusion.resident.is_trellis()`.
    pub(crate) fn draft_fusion_input_basis(&self) -> Option<magnitude_family_contracts::InputBasis> {
        self.draft_input_basis
            .filter(|_| self.draft_fusion().is_some_and(|w| w.resident.is_trellis()))
    }

    /// Resolve the ordered checked-entry topology from the same weight facts
    /// used for import and residency.
    pub(crate) fn program_plan(
        &self,
        definition: &ModelDefinition,
        history: KvCodec,
    ) -> Result<ProgramPlan, PlanError> {
        // Bindings name an output projection whether or not it is placed.
        // Avoid cloning the entire weight list when `unplaced_output` adds no
        // matching entries (always true before `finalize_readout`).
        fn combine_planned<'a>(
            placed: &'a [WeightPlan],
            unplaced: &[WeightPlan],
            head: bool,
        ) -> std::borrow::Cow<'a, [WeightPlan]> {
            if unplaced.is_empty()
                || !unplaced
                    .iter()
                    .any(|weight| head_component_scope(weight.role.scope) == Ok(head))
            {
                return std::borrow::Cow::Borrowed(placed);
            }
            let mut combined = Vec::with_capacity(placed.len() + unplaced.len());
            combined.extend_from_slice(placed);
            combined.extend(
                unplaced
                    .iter()
                    .filter(|weight| head_component_scope(weight.role.scope) == Ok(head))
                    .cloned(),
            );
            std::borrow::Cow::Owned(combined)
        }
        let target = combine_planned(&self.target, &self.unplaced_output, false);
        let head = self
            .head()
            .map(|head| combine_planned(head, &self.unplaced_output, true));
        let vision = self.vision.as_deref();
        let _guard = ProgramPlanLookupGuard::enter(self, &target, head.as_deref(), vision);
        super::programs::derive_program_plan(
            definition,
            &target,
            head.as_deref(),
            vision,
            &self.host_tables,
            &self.readout_choices,
            self.bank.as_ref(),
            self.copies_token_rows(),
            history,
        )
    }

    /// Plan every selected weight of a load of `limits` drafting by
    /// `method`. Packed weights become resident in `layout`
    /// (`resident_layout` of the engine's execution path and device
    /// backend); streamed tables stage for the load's flights and land the
    /// rows its reads of selected rows name (`selected_read_rows`).
    pub fn derive(
        manifest: &PackageManifest,
        definition: &ModelDefinition,
        selection: ComponentSelection,
        layout: Layout,
        method: super::PlannedMethod,
        limits: super::ResourceLimits,
    ) -> Result<Self, String> {
        Self::derive_components(
            manifest.identity,
            &manifest.target.tensors,
            manifest
                .projector
                .as_ref()
                .map(|projector| (projector.identity, projector.tensors.as_slice())),
            manifest
                .draft
                .as_ref()
                .map(|draft| (draft.identity, draft.tensors.as_slice())),
            definition,
            selection,
            layout,
            method,
            limits,
        )
    }

    /// Plan resident representations from a pre-download header bundle.
    /// The resulting plan describes bytes and formats but cannot import
    /// weights until a payload-backed `Package` is opened separately.
    pub fn derive_headers(
        headers: &PackageHeaders,
        definition: &ModelDefinition,
        selection: ComponentSelection,
        layout: Layout,
        method: super::PlannedMethod,
        limits: super::ResourceLimits,
    ) -> Result<Self, String> {
        let identity = headers.identity();
        let projector = headers
            .projector()
            .map(|directory| {
                identity
                    .projector
                    .map(|component| (component, directory.tensors.as_slice()))
                    .ok_or_else(|| "projector header has no component identity".to_owned())
            })
            .transpose()?;
        let manifest = headers.manifest();
        Self::derive_components(
            identity,
            &headers.target().tensors,
            projector,
            manifest
                .draft
                .as_ref()
                .map(|draft| (draft.identity, draft.tensors.as_slice())),
            definition,
            selection,
            layout,
            method,
            limits,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn derive_components(
        identity: PackageIdentity,
        target_tensors: &[TensorDescriptor],
        projector: Option<(ArtifactIdentity, &[TensorDescriptor])>,
        draft: Option<(ArtifactIdentity, &[TensorDescriptor])>,
        definition: &ModelDefinition,
        selection: ComponentSelection,
        layout: Layout,
        method: super::PlannedMethod,
        limits: super::ResourceLimits,
    ) -> Result<Self, String> {
        definition.validate().map_err(|e| e.to_string())?;
        if identity != definition.artifact_identity {
            return Err("load plan package identity mismatch".into());
        }
        // Every lane of the load may name a streamed table's rows: the
        // target's, and a drafter head's, whose embedding may be the
        // target's.
        let reads = TableReads {
            flights: TableFlights { flights: limits.flights(), lanes: 1 + usize::from(selection.head), fronts: false },
            selected_rows: selected_read_rows(definition, method, limits)?,
        };
        let target_component = ArtifactComponent {
            kind: ArtifactComponentKind::Target,
            identity: identity.target,
        };
        let decoder = &definition.decoder;
        let target_form = ResidentForm {
            activation: activation_dtype(decoder.activation_dtype),
            layout,
        };
        let target_role = |kind| WeightRole {
            scope: WeightScope::Target,
            kind,
        };
        let mut target = Vec::new();
        // A per-layer entry projects the embedding on the device; its table
        // is a host table.
        let per_layer_weights = decoder.entry.per_layer.iter().flat_map(|entry| {
            [
                (
                    target_role(WeightKind::PerLayerModelProjection),
                    &entry.projection,
                ),
                (
                    target_role(WeightKind::PerLayerProjectionNorm),
                    &entry.projection_norm.weight,
                ),
            ]
        });
        // The per-layer entry's table is a host table; a step assembles at
        // most its launch's row class of its rows.
        let step_rows = magnitude_batching::row_class(limits.max_launch_rows)
            .ok_or("the launch rows have no row class")? as u64;
        let target_index = TensorIndex::new(target_tensors);
        let host_tables = decoder
            .entry
            .per_layer
            .iter()
            .map(|entry| (target_role(WeightKind::PerLayerTable), &entry.table))
            .map(|(role, descriptor)| {
                host_table(
                    &target_index,
                    target_component,
                    role,
                    descriptor,
                    target_form,
                    step_rows,
                )
            })
            .collect::<Result<Vec<_>, String>>()?;
        let decoder_weights = operators::decoder_weights(decoder);
        let exit_weights = operators::exit_weights(decoder);
        let mut target_weights = Vec::with_capacity(
            2 + decoder.entry.per_layer.as_ref().map_or(0, |_| 2)
                + decoder_weights.len()
                + exit_weights.len(),
        );
        target_weights.push((target_role(WeightKind::Embedding), &decoder.entry.embedding));
        if let Some(magnitude_family_contracts::EntryNorm::Rms { norm, .. }) = &decoder.entry.norm {
            target_weights.push((target_role(WeightKind::EntryNorm), &norm.weight));
        }
        target_weights.extend(per_layer_weights);
        target_weights.extend(decoder_weights);
        target_weights.extend(exit_weights);
        // Chained drafting (MTP / target-reading MTP) embeds each pass's
        // device-selected token on the next pass inside one device graph.
        // Holding the embedding table whole avoids a host timeline round trip
        // (`landed_read`) between every pair of consecutive draft steps when
        // memory allows. Metal (`Layout::Rows32`) also holds untied embeddings
        // whole on plain/block-drafted loads for the same reason. Whenever we
        // hold untied embeddings whole opportunistically (including chained
        // MTP on every layout), retain the streamed `DeviceTable` plan as a
        // fallback so partial streamed-MoE banks or tight resident fits can
        // reclaim the embedding table via `with_streamed_embedding` (native_head
        // and domain/head already support `landed_read` on chained passes).
        // Discrete layouts (`Mma16`, `Rows16`) keep large untied embeddings
        // streamed by default on non-chained loads.
        let require_whole_embeddings =
            selection.head && method.draft_form() == Some(crate::DraftForm::Chained);
        let read_whole_embeddings = layout == Layout::Rows32 || require_whole_embeddings;
        let mut streamed_embedding = None;
        let exit_output = operators::exit_output_descriptor(decoder)
            .map_err(|error| error.to_string())?;
        target_weights.push((target_role(WeightKind::Output), exit_output.as_ref()));
        push_weights(
            &mut target,
            &target_index,
            target_component,
            target_weights,
            target_form,
            reads,
            read_whole_embeddings,
            read_whole_embeddings.then_some(&mut streamed_embedding),
        )?;

        // The executed definition carries at most one drafter.
        if selection.head && definition.head.is_some() == definition.draft.is_some() {
            return Err(
                "head execution was selected without exactly one drafter definition".into(),
            );
        }
        if definition.vision.is_some() && projector.is_none() {
            return Err("vision definition requires a projector component".into());
        }
        // An optional draft or projector can remain in the opened package
        // after semantic admission rejected it. Only an admitted definition
        // requires its component; an unbound artifact contributes no weights.
        // A draft head may be stored in the draft component too.
        let separate_head = definition
            .head
            .as_ref()
            .is_some_and(|head| head.component == HeadComponent::Draft);
        if (definition.draft.is_some() || separate_head) && draft.is_none() {
            return Err("draft component and draft definition disagree".into());
        }
        if selection.vision && definition.vision.is_none() {
            return Err("vision execution was selected without a vision definition".into());
        }
        let push_all = |plans: &mut Vec<WeightPlan>,
                        tensors: &TensorIndex<'_>,
                        component: ArtifactComponent,
                        weights: Vec<(WeightRole, &WeightDescriptor)>| {
            push_weights(
                plans,
                tensors,
                component,
                weights,
                target_form,
                reads,
                read_whole_embeddings,
                None,
            )
        };
        let head = match (selection.head, &definition.head, &definition.draft, draft) {
            (false, ..) => None,
            (true, Some(head), None, draft) => {
                let draft_index;
                let (tensors, component) = match (head.component, draft) {
                    (HeadComponent::Target, _) => (&target_index, target_component),
                    (HeadComponent::Draft, Some((identity, tensors))) => {
                        draft_index = TensorIndex::new(tensors);
                        (
                            &draft_index,
                            ArtifactComponent {
                                kind: ArtifactComponentKind::Draft,
                                identity,
                            },
                        )
                    }
                    (HeadComponent::Draft, None) => {
                        return Err("the selected drafter has no component".into());
                    }
                };
                let mut plans = Vec::new();
                push_all(
                    &mut plans,
                    tensors,
                    component,
                    operators::head_weights(head).map_err(|error| error.to_string())?,
                )?;
                narrow_head_routed_experts(&mut plans, target_form, layout)?;
                if let Some(shortlist) = plan_head_shortlist(
                    definition,
                    head,
                    &target,
                    &target_index,
                    target_form,
                    layout,
                )? {
                    plans.push(shortlist);
                }
                Some(HeadWeightsPlan {
                    weights: plans,
                    own_history: head.history == HeadHistory::Own,
                    residual_conditioning: head
                        .residual_conditioning()
                        .then(|| head.conditioning_width(&definition.decoder)),
                })
            }
            (true, None, Some(separate), Some((identity, tensors))) => {
                let component = ArtifactComponent {
                    kind: ArtifactComponentKind::Draft,
                    identity,
                };
                let draft_index = TensorIndex::new(tensors);
                // The fusion is read by every target step, so it is resident
                // with the target; the drafter's own weights load with it.
                let fusion_start = target.len();
                push_all(
                    &mut target,
                    &draft_index,
                    component,
                    operators::draft::fusion_weights(separate).to_vec(),
                )?;
                narrow_draft_dense_weights(&mut target[fusion_start..], target_form, layout)?;
                let mut plans = Vec::new();
                push_all(
                    &mut plans,
                    &draft_index,
                    component,
                    operators::draft::draft_weights(separate).map_err(|error| error.to_string())?,
                )?;
                narrow_head_routed_experts(&mut plans, target_form, layout)?;
                narrow_draft_dense_weights(&mut plans, target_form, layout)?;
                if let Some(shortlist) = plan_draft_shortlist(
                    definition,
                    separate,
                    &target,
                    &target_index,
                    target_form,
                    layout,
                )? {
                    plans.push(shortlist);
                }
                Some(HeadWeightsPlan {
                    weights: plans,
                    own_history: false,
                    residual_conditioning: None,
                })
            }
            _ => return Err("the selected drafter has no component".into()),
        };

        let vision = selection
            .vision
            .then_some(definition.vision.as_deref())
            .flatten()
            .map(|vision| {
                let (projector_identity, projector_tensors) =
                    projector.ok_or("vision definition requires a projector component")?;
                let component = ArtifactComponent {
                    kind: ArtifactComponentKind::Projector,
                    identity: projector_identity,
                };
                plan_vision(projector_tensors, component, vision, layout)
            })
            .transpose()?;
        let capacity = target.len()
            + head.as_ref().map_or(0, |head| head.weights.len())
            + vision.as_ref().map_or(0, Vec::len);
        let mut role_index = fx_map_with_capacity(capacity);
        let dup_err = |plan: &WeightPlan| {
            format!(
                "load plan contains duplicate semantic role {:?}/{:?}",
                plan.component, plan.role
            )
        };
        for (i, plan) in target.iter().enumerate() {
            match role_index.entry(plan.role) {
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(WeightSlot::Target(i));
                }
                std::collections::hash_map::Entry::Occupied(_) => {
                    if target[..i]
                        .iter()
                        .any(|prev| prev.component == plan.component && prev.role == plan.role)
                    {
                        return Err(dup_err(plan));
                    }
                }
            }
        }
        if let Some(head) = &head {
            for (i, plan) in head.weights.iter().enumerate() {
                match role_index.entry(plan.role) {
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        entry.insert(WeightSlot::Head(i));
                    }
                    std::collections::hash_map::Entry::Occupied(_) => {
                        if target
                            .iter()
                            .chain(&head.weights[..i])
                            .any(|prev| prev.component == plan.component && prev.role == plan.role)
                        {
                            return Err(dup_err(plan));
                        }
                    }
                }
            }
        }
        if let Some(vision) = &vision {
            for (i, plan) in vision.iter().enumerate() {
                match role_index.entry(plan.role) {
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        entry.insert(WeightSlot::Vision(i));
                    }
                    std::collections::hash_map::Entry::Occupied(_) => {
                        if target
                            .iter()
                            .chain(head.as_ref().map_or(&[][..], |head| head.weights.as_slice()))
                            .chain(&vision[..i])
                            .any(|prev| prev.component == plan.component && prev.role == plan.role)
                        {
                            return Err(dup_err(plan));
                        }
                    }
                }
            }
        }

        let load = Self {
            target,
            head,
            vision,
            host_tables,
            readout_candidates: Vec::new(),
            readout_choices: Vec::new(),
            unplaced_output: Vec::new(),
            streamed_embedding,
            bank: None,
            record_ports: None,
            recorded_routes: false,
            decode_rows: magnitude_kernels::constants::VERIFY_ROWS,
            head_steps: method.head_steps(),
            prefill_submission: crate::programs::graph::PrefillSubmission::Graphed,
            parks_drafter_for_prefill: false,
            target_readout_vocabulary: None,
            draft_input_basis: definition.draft.as_ref().and_then(|draft| draft.input_basis),
            role_index,
            bank_table_index: fx_map(),
        };
        Ok(load)
    }

    /// The load as `backend`'s native import entries import it: through
    /// record ports, whose tables its weights' storage holds where the
    /// backend binds them.
    pub fn with_record_ports(self, backend: seismic::BackendName) -> Self {
        Self {
            record_ports: Some(backend),
            ..self
        }
    }

    /// Size any expert bank built from this load for at most `decode_rows`
    /// rows per decode step (`1..=VERIFY_ROWS`).
    pub(crate) fn with_decode_rows(mut self, decode_rows: u64) -> Self {
        self.decode_rows = decode_rows.clamp(1, magnitude_kernels::constants::VERIFY_ROWS);
        self
    }

    /// Size any expert bank built from this load for at most `head_steps`
    /// chained passes per native head launch (`>= 1`).
    pub(crate) fn with_head_steps(mut self, head_steps: u64) -> Self {
        self.head_steps = head_steps.max(1);
        self
    }

    /// The stored target-prefill submission policy for this load.
    pub fn prefill_submission(&self) -> crate::programs::graph::PrefillSubmission {
        self.prefill_submission
    }

    pub fn parks_drafter_for_prefill(&self) -> bool {
        self.parks_drafter_for_prefill
    }

    /// Additional device staging bytes held by streamed tables when a prompt
    /// group opens at `places` beyond the 1-place floor, matching runtime
    /// `ProgramFamily::group_demand` (`DeviceTable::staging_bytes`). Excludes
    /// tables owned by the expert bank (whose stagings are accounted in
    /// `ExpertBankPlan::placed_demand`) and deduplicates tied weights.
    pub fn streamed_table_staging_delta(&self, places: usize) -> Result<u64, String> {
        if places <= 1 {
            return Ok(0);
        }
        let mut seen = std::collections::HashSet::new();
        let mut total = 0u64;
        for weight in self
            .target
            .iter()
            .chain(self.head.iter().flat_map(|head| head.weights.iter()))
        {
            if weight.streamed().is_none() {
                continue;
            }
            if self
                .bank
                .as_ref()
                .is_some_and(|bank| bank.tables.iter().any(|table| table.has_role(weight.role)))
            {
                continue;
            }
            if !seen.insert((&weight.component.identity, &weight.descriptor.name)) {
                continue;
            }
            let grown = weight
                .staging_bytes(places)?
                .saturating_sub(weight.staging_bytes(1)?);
            total = total
                .checked_add(grown)
                .ok_or_else(|| "a group's streamed table stagings overflow".to_owned())?;
        }
        Ok(total)
    }

    /// Bind the target-prefill submission policy once from the target device's
    /// capabilities ([`ExecutionPlanDraft::prepare`]).
    pub fn with_prefill_submission(
        mut self,
        prefill_submission: crate::programs::graph::PrefillSubmission,
    ) -> Self {
        self.prefill_submission = prefill_submission;
        self
    }

    /// Whether this load carries an optional narrow `DraftOutput` coarse-shortlist
    /// projection in its drafter head weights.
    pub fn has_draft_shortlist(&self) -> bool {
        self.head
            .as_ref()
            .is_some_and(|head| head.weights.iter().any(|w| w.role.kind == WeightKind::DraftOutput))
    }

    /// Storage bytes of any optional `DraftOutput` coarse-shortlist weight (`0` if absent).
    pub fn draft_shortlist_bytes(&self) -> Result<u64, String> {
        let Some(head) = &self.head else {
            return Ok(0);
        };
        let mut total = 0u64;
        for w in &head.weights {
            if w.role.kind == WeightKind::DraftOutput {
                total = total
                    .checked_add(self.weight_storage_bytes(w)?)
                    .ok_or_else(|| "draft shortlist byte count overflows".to_owned())?;
            }
        }
        Ok(total)
    }

    /// Storage bytes of the target's `Output` projection (`0` if absent).
    pub fn target_output_bytes(&self) -> Result<u64, String> {
        let role = WeightRole {
            scope: WeightScope::Target,
            kind: WeightKind::Output,
        };
        match self.target_weight(role) {
            Some(weight) => self.weight_storage_bytes(weight),
            None => Ok(0),
        }
    }

    /// Drop any optional `DraftOutput` coarse-shortlist weight so the drafter
    /// falls back to the target's `Output` projection when the streamed expert
    /// bank residency it displaces outweighs its readout speedup.
    pub fn without_draft_shortlist(mut self) -> Self {
        if let Some(head) = &mut self.head {
            let before = head.weights.len();
            head.weights.retain(|w| w.role.kind != WeightKind::DraftOutput);
            if head.weights.len() != before {
                self.rebuild_role_index();
            }
        }
        self
    }

    /// Whether the target's embedding table is currently planned streamed
    /// (`Holding::Streamed`).
    pub(crate) fn has_streamed_embedding(&self) -> bool {
        self.target.iter().any(|w| {
            w.role
                == WeightRole {
                    scope: WeightScope::Target,
                    kind: WeightKind::Embedding,
                }
                && w.streamed().is_some()
        })
    }

    /// Whether this load holds a streamed (`DeviceTable`) fallback for a whole
    /// target embedding table that can be reclaimed when streaming experts or
    /// fitting under a tight memory budget.
    pub(crate) fn has_streamed_embedding_fallback(&self) -> bool {
        self.streamed_embedding.is_some()
    }

    /// Upper bound on weight storage bytes that switching the target embedding
    /// to its streamed (`DeviceTable`) fallback could reclaim (`0` when no
    /// fallback exists).
    pub(crate) fn streamed_embedding_reclaimable_bytes(&self) -> u64 {
        let Some(streamed) = self.streamed_embedding.as_ref() else {
            return 0;
        };
        self.target
            .iter()
            .find(|w| w.role == streamed.role)
            .and_then(|whole| self.weight_storage_bytes(whole).ok())
            .unwrap_or(u64::MAX)
    }

    /// Replace the target's opportunistically whole embedding weight with its
    /// streamed (`DeviceTable`) fallback, reclaiming the whole table's bytes
    /// (e.g. for resident expert slots in a partial streamed MoE bank). Returns
    /// `None` when no fallback exists (already streamed, tied to output, small,
    /// or required whole for chained MTP).
    pub(crate) fn with_streamed_embedding(mut self) -> Option<Self> {
        let streamed = self.streamed_embedding.take()?;
        let slot = self
            .target
            .iter_mut()
            .find(|w| w.role == streamed.role)
            .expect("a streamed embedding fallback matches its planned target embedding");
        *slot = streamed;
        self.rebuild_role_index();
        Some(self)
    }

    /// Resolve how target-prefill launches of `rows` rows submit under `limits`
    /// using this load's single stored [`PrefillSubmission`] decision, folded
    /// with `direct_prefill_once` so `block.rs`, `certify.rs`, and `prepared.rs`
    /// share one authority for `Stage::Run` submission mode.
    pub fn target_prefill_submission(
        &self,
        rows: u64,
        limits: crate::ResourceLimits,
    ) -> crate::programs::graph::SubmissionMode {
        if self.direct_prefill_once() && rows > magnitude_kernels::constants::VERIFY_ROWS {
            return crate::programs::graph::SubmissionMode::Direct;
        }
        self.prefill_submission.mode_for_target_prefill(rows, limits)
    }

    #[cfg(test)]
    pub(crate) fn with_direct_prefill_once(mut self, direct: bool) -> Self {
        if let Some(bank) = &mut self.bank {
            bank.direct_prefill_once = direct;
        }
        self
    }

    /// Every byte `weight`, one of this load's, holds: its allocations
    /// (`WeightPlan::storage_bytes`) and the record table its storage holds
    /// (Seismic's rule, `seismic::record_table_bytes`).
    pub fn weight_storage_bytes(&self, weight: &WeightPlan) -> Result<u64, String> {
        self.weight_storage_demand(weight)?.checked_bytes()
            .ok_or_else(|| "resident weight byte count overflows".to_owned())
    }

    /// A weight's physical demand ([`Self::weight_storage_bytes`]) by where
    /// each of its allocations lies: its device storage is
    /// [`Self::weight_device_allocations`].
    pub fn weight_storage_demand(&self, weight: &WeightPlan) -> Result<ClaimDemand, String> {
        let bytes = weight.storage_bytes()?;
        let device = self
            .weight_device_allocation_sizes(weight)?
            .into_iter()
            .try_fold(0u64, u64::checked_add)
            .ok_or("device weight storage overflows")?;
        // A banked weight's resident bytes are granules of the bank's pool.
        let pooled = ClaimDemand::pooled(crate::planning::BankTier::Bank, weight.resident_bytes);
        if weight.banked().is_some() {
            return pooled.checked_plus(ClaimDemand { device, ..ClaimDemand::default() }).ok_or_else(|| "banked weight demand overflows".to_owned());
        }
        if weight.stored_in_slots() {
            if let Some(table) = self.bank_table(weight) {
                // StoredTable::new claims every record at load, not its
                // floor, a granule each (`BankTable::plan`). Its own slot
                // address table (`Slots::allocate_table`) replaces the
                // ordinary record table, in host-shared storage.
                let directory = bytes.checked_sub(weight.resident_bytes).ok_or("stored table directory charge underflows")?;
                let slot_table = seismic::record_table_bytes(table.records.get())
                    .ok_or_else(|| "stored table record table byte count overflows".to_owned())?;
                let shared = directory.checked_add(slot_table).ok_or("stored table shared demand overflows")?;
                return pooled.checked_plus(ClaimDemand { shared, ..ClaimDemand::default() }).ok_or_else(|| "stored table demand overflows".to_owned());
            }
            return Ok(ClaimDemand { shared: bytes, device, ..ClaimDemand::default() });
        }
        // DeviceTable owns ordinary slots and regular staging, but its
        // directory, landed-read staging and notice are host-shared.
        let [directory, _, landed, notice] = weight.streamed_bytes()?;
        let shared = directory.checked_add(landed).and_then(|bytes| bytes.checked_add(notice))
            .ok_or("streamed table shared storage overflows")?;
        Ok(ClaimDemand { device, shared, ..ClaimDemand::default() })
    }

    /// The bank's own table of `weight`, a table whose slots the host fills
    /// (`WeightPlan::stored_in_slots`), where the bank holds it.
    fn bank_table(&self, weight: &WeightPlan) -> Option<&super::bank::BankTable> {
        let bank = self.bank.as_ref()?;
        self.bank_table_index
            .get(&weight.role)
            .and_then(|&index| bank.tables.get(index))
    }

    /// The device storage `weight`, one of this load's, allocates from the
    /// device's own memory (a dedicated device's blocks,
    /// `seismic::device_block_packing`), each allocation in the order its
    /// import makes it: its resident tensor, packing bound and scale, the
    /// record table its import binds (Seismic's rule,
    /// `seismic::record_table_bytes`; ordinary record tables use
    /// `DeviceInner::allocate` on every backend, independently of the
    /// tensor's own placement) and a streamed table's staging. A banked
    /// stack's records lie in the bank's reserved pages, and a stored
    /// table's slots and every table's directory, landing staging and
    /// notice in host-shared storage, outside these. Their sum is the
    /// weight's device demand.
    fn weight_device_allocation_sizes(&self, weight: &WeightPlan) -> Result<[u64; 5], String> {
        let tables = match self.record_ports {
            // CPU `import_dense` / `repack_weight` do not declare `records (result 0)`,
            // so whole-imported weights allocate no record table on CPU.
            Some(BackendName::Cpu) if matches!(weight.holding, Holding::Whole) => 0,
            Some(_) => seismic::record_table_bytes(weight.record_table_entries()?)
                .ok_or_else(|| "record table byte count overflows".to_owned())?,
            None => 0,
        };
        if weight.stored_in_slots() {
            // The bank's own table replaces the ordinary record table.
            Ok([if self.bank_table(weight).is_some() { 0 } else { tables }, 0, 0, 0, 0])
        } else {
            Ok([
                if weight.banked().is_some() { 0 } else { weight.resident_bytes },
                weight.bound.checked_mul(4).ok_or("packing bound byte count overflows")?,
                weight.scale.as_ref().map_or(0, |scale| scale.resident_bytes),
                tables,
                weight.streamed_bytes()?[1],
            ])
        }
    }

    pub fn weight_device_allocations(&self, weight: &WeightPlan) -> Result<Vec<u64>, String> {
        Ok(self
            .weight_device_allocation_sizes(weight)?
            .into_iter()
            .filter(|bytes| *bytes > 0)
            .collect())
    }

    /// Device-store allocation sizes `(owner, bytes)` for non-bank resident
    /// weights (weights outside the expert bank's unpooled allocations).
    pub fn non_bank_device_allocations(&self) -> Result<Vec<(usize, u64)>, String> {
        let capacity = self.target.len()
            + self.head().map_or(0, <[WeightPlan]>::len)
            + self.vision.as_ref().map_or(0, Vec::len);
        let mut allocations = Vec::with_capacity(capacity * 2);
        visit_weight_storages(self, |owner, weight| {
            for bytes in self.weight_device_allocation_sizes(weight)? {
                if bytes > 0 {
                    allocations.push((owner, bytes));
                }
            }
            Ok(())
        })?;
        Ok(allocations)
    }

    /// Every device allocation of the load's weights
    /// ([`Self::weight_device_allocations`]) tagged with its owning component
    /// index (`0` target, `1` head, `2` vision) in the order the load imports
    /// them, each storage once: what a replay of the device's per-entry block
    /// allocator places.
    pub fn device_allocations(&self) -> Result<Vec<(usize, u64)>, String> {
        let mut allocations = self.non_bank_device_allocations()?;
        if let Some(bank) = &self.bank {
            for bytes in bank.unpooled_device_allocations()? {
                allocations.push((0, bytes));
            }
        }
        Ok(allocations)
    }

    /// Largest single device/upload allocation required to import and hold this
    /// load's weights: every resident non-bank weight tensor, every expert bank
    /// single allocation (lent records, unpooled buffers, pool blocks), and
    /// each component's peak single-tensor upload buffer.
    pub fn largest_single_device_allocation(&self) -> Result<u64, String> {
        let mut largest = self
            .non_bank_device_allocations()?
            .into_iter()
            .map(|(_, bytes)| bytes)
            .max()
            .unwrap_or(0);
        if let Some(bank) = &self.bank {
            largest = largest.max(bank.largest_single_allocation()?);
        }
        largest = largest
            .max(self.target_staging_peak_bytes())
            .max(self.head_upload_peak_bytes())
            .max(self.vision_upload_peak_bytes());
        Ok(largest)
    }

    /// Offer lossless bounded-selection views of the target's output
    /// projection where every reader of it can read them at no loss: a Q8_0
    /// projection without a soft cap. Indexed policies require the
    /// canonical table, so there the projection keeps its packed form, as
    /// does a head's own projection. A separate drafter that projects
    /// through the target's projection reads its full logits through the
    /// views' full pass, as every reader of a class the levels do not serve
    /// does. A view becomes resident, in place of the packed projection, only
    /// after whole-recipe class-cost qualification.
    pub fn with_readout_candidates(mut self, definition: &ModelDefinition) -> Result<Self, String> {
        let mut indexed = fx_set();
        if let Some(head) = &definition.head {
            for (index, block) in head.blocks.iter().enumerate() {
                if matches!(
                    &block.readout.policy,
                    magnitude_family_contracts::ProposalReadoutPolicy::Clustered { .. }
                ) {
                    let scope = match &block.readout.projection {
                        magnitude_family_contracts::VocabularyProjection::Target => {
                            WeightScope::Target
                        }
                        magnitude_family_contracts::VocabularyProjection::Own { .. } => {
                            WeightScope::HeadBlock(
                                u32::try_from(index).map_err(|_| "head block index exceeds u32")?,
                            )
                        }
                    };
                    indexed.insert(scope);
                }
            }
        }
        let select = |weights: &[WeightPlan]| -> Result<Vec<WeightPlan>, String> {
            let mut views = Vec::new();
            for weight in weights {
                // The views' full pass serves every row the bounded levels
                // do not. It is measured against the packed projection's
                // only for 8-bit codes (Q8_0 projections) without a soft
                // cap, so only those are offered.
                let depth = ProgressiveCodeDepth::Eight;
                let admitted = weight.role.kind == WeightKind::Output
                    && weight.role.scope == WeightScope::Target
                    && definition.decoder.exit.softcap.is_none_or(|cap| cap == 0.0)
                    && !indexed.contains(&weight.role.scope)
                    && weight.scale.is_none()
                    && weight.descriptor.transforms.is_empty()
                    && weight.upload == weight.source;
                if !admitted {
                    continue;
                }
                let placed = crate::import_transforms::progressive_matrix(
                    depth,
                    &weight.shape,
                    weight.source,
                )
                .is_some();
                if !placed {
                    continue;
                }
                for plane in ProgressivePlane::ALL {
                    let mut descriptor = WeightDescriptor {
                        transforms: vec![ImportTransform::Progressive { plane, depth }],
                        ..weight.descriptor.clone()
                    };
                    // The weight has no transforms: its shape is as stored.
                    let shape = crate::import_transforms::admit_transforms(
                        &descriptor,
                        &weight.shape,
                        weight.source,
                    )?;
                    descriptor.shape = shape.clone();
                    let element = crate::progressive::element(plane);
                    views.push(WeightPlan {
                        role: WeightRole {
                            scope: weight.role.scope,
                            kind: WeightKind::OutputPlane(plane),
                        },
                        component: weight.component,
                        source: weight.source,
                        upload: element,
                        resident: element,
                        source_bytes: representation_bytes(element, &shape)?,
                        resident_bytes: representation_bytes(element, &shape)?,
                        descriptor,
                        shape,
                        scale: None,
                        bound: 0,
                        holding: Holding::Whole,
                        slice: crate::mesh::AxisSlice::Full,
                    });
                }
            }
            Ok(views)
        };
        self.readout_candidates = select(&self.target)?;
        Ok(self)
    }

    /// Commit the stored forms before resource admission. A scope with a
    /// reader's choice is stored as its views: they are
    /// placed, and its packed projection is planned and not placed
    /// (`unplaced_output`), so every reader of the scope reads the views.
    /// Unselected transient views are discarded.
    pub fn finalize_readout(mut self, choices: &[ReadoutClassChoice]) -> Result<Self, String> {
        if !self.readout_choices.is_empty() && self.readout_choices == choices {
            return Ok(self);
        }
        let mut scopes = fx_set();
        let mut recipes = fx_set();
        for choice in choices {
            if choice.rows.contains(&0) {
                return Err("a certified readout class needs nonzero selected rows".into());
            }
            if !recipes.insert((choice.scope, choice.norm_scope, choice.prepared)) {
                return Err("readout choices duplicate a semantic recipe".into());
            }
            scopes.insert(choice.scope);
            if !ProgressivePlane::ALL.into_iter().all(|plane| {
                self.readout_candidates.iter().any(|weight| {
                    weight.role
                        == WeightRole {
                            scope: choice.scope,
                            kind: WeightKind::OutputPlane(plane),
                        }
                })
            }) {
                return Err(
                    "readout choice has no complete qualified candidate representation".into(),
                );
            }
        }
        for candidate in std::mem::take(&mut self.readout_candidates) {
            if !scopes.contains(&candidate.role.scope) {
                continue;
            }
            if head_component_scope(candidate.role.scope)? {
                self.head
                    .as_mut()
                    .ok_or("qualified head representation has no head component")?
                    .weights
                    .push(candidate);
            } else {
                self.target.push(candidate);
            }
        }
        for scope in scopes {
            let output = WeightRole {
                scope,
                kind: WeightKind::Output,
            };
            let placed = if head_component_scope(scope)? {
                &mut self
                    .head
                    .as_mut()
                    .ok_or("qualified head representation has no head component")?
                    .weights
            } else {
                &mut self.target
            };
            let index = placed
                .iter()
                .position(|weight| weight.role == output)
                .ok_or("a selected readout scope has no output projection")?;
            self.unplaced_output.push(placed.remove(index));
        }
        self.readout_choices = choices.to_vec();
        self.rebuild_role_index();
        Ok(self)
    }

    /// The output projection of `scope` as planned, placed or not.
    pub(crate) fn planned_output(&self, scope: WeightScope) -> Option<&WeightPlan> {
        let role = WeightRole {
            scope,
            kind: WeightKind::Output,
        };
        self.weight_by_role(role)
            .or_else(|| self.unplaced_output.iter().find(|weight| weight.role == role))
            .or_else(|| self.readout_candidates.iter().find(|weight| weight.role == role))
    }

    pub fn readout_choices(&self) -> &[ReadoutClassChoice] {
        &self.readout_choices
    }

    pub(crate) fn readout_candidates(&self) -> &[WeightPlan] {
        &self.readout_candidates
    }

    /// Every weight the plan names, for the kernels prepared over it: the
    /// placed weights, the output projections stored as planes (planned and
    /// not placed, which a finalized plan's packed readers still bind) and
    /// the optional views preparation may import under its transient
    /// budget. Final residency, assessment and ordinary graphs use only
    /// `weights()`.
    pub(crate) fn planned_weights(&self) -> impl Iterator<Item = &WeightPlan> {
        self.weights()
            .chain(self.unplaced_output.iter())
            .chain(self.readout_candidates.iter())
    }

    pub fn weights(&self) -> impl Iterator<Item = &WeightPlan> {
        self.target
            .iter()
            .chain(self.head().into_iter().flatten())
            .chain(self.vision.iter().flatten())
    }

    /// Whether its steps that read selected tokens notify the host of them
    /// (`EntryNotice`): it has a stored table, whose filler learns from them
    /// the rows a step names.
    pub(crate) fn notifies_selection(&self) -> bool {
        self.weights().any(WeightPlan::stored_in_slots)
    }

    /// Whether its steps of host tokens keep them in the bound token rows,
    /// so a graph past the entry reads the step's token rows as a device
    /// tensor whatever their source: an n-gram input's, or the chain's
    /// (`Self::chains_front`), whose head launch behind each pass reads the
    /// pass's token rows (`guess_chain`).
    pub(crate) fn keeps_token_rows(&self) -> bool {
        self.weights().any(|weight| weight.role.kind == WeightKind::NGramTable) || self.chains_front()
    }

    /// Whether the target graph carries host-supplied front-row guesses into
    /// `routed_step` (`kept_guesses`, `GroupRows::guesses`): any banked load
    /// with a drafter (embedded head or separate drafter such as DSpark /
    /// DFlash) can run front rows on verify passes.
    pub(crate) fn fronts_target(&self) -> bool {
        self.bank.is_some() && self.head.is_some()
    }

    /// Whether its decode passes chain an embedded head behind each pass
    /// (`crate::TwoRowDecode`, `guess_chain`, `TableFlights::fronts`): a banked
    /// load whose drafter is an embedded head of its own history.
    pub(crate) fn chains_front(&self) -> bool {
        self.bank.is_some() && self.head.as_ref().is_some_and(|head| head.own_history)
    }

    /// The plan with each streamed table's stagings counting the front head
    /// launch where it chains (`TableFlights::fronts`): what attaching or
    /// removing the expert bank decides.
    pub(super) fn with_front_stagings(mut self) -> Self {
        let fronts = self.chains_front();
        let weights = self
            .target
            .iter_mut()
            .chain(self.head.iter_mut().flat_map(|head| head.weights.iter_mut()))
            .chain(self.vision.iter_mut().flatten());
        for weight in weights {
            if let Holding::Streamed(StreamedRows { fill: TableFill::Imported(flights), .. }) = &mut weight.holding {
                flights.fronts = fronts;
            }
        }
        self
    }

    /// Whether its steps' entries hold the token row copy
    /// (`selection_notice`): it notifies selections
    /// ([`Self::notifies_selection`]), keeps host token rows
    /// ([`Self::keeps_token_rows`]), or keeps host front-row guesses
    /// ([`Self::fronts_target`]).
    pub(crate) fn copies_token_rows(&self) -> bool {
        self.notifies_selection() || self.keeps_token_rows() || self.fronts_target()
    }
}

pub(super) fn validate_unique_roles<'a>(
    plans: impl Iterator<Item = &'a WeightPlan>,
) -> Result<(), String> {
    let mut roles = fx_set_with_capacity(plans.size_hint().0);
    for plan in plans {
        if !roles.insert((plan.component, plan.role)) {
            return Err(format!(
                "load plan contains duplicate semantic role {:?}/{:?}",
                plan.component, plan.role
            ));
        }
    }
    Ok(())
}

/// The dense element dtype of a decoder's activations.
pub(crate) fn activation_dtype(dtype: ActivationDType) -> DType {
    match dtype {
        ActivationDType::F16 => DType::F16,
        ActivationDType::BF16 => DType::BF16,
    }
}

/// The per-layer entry (Gemma PLE, `EntryForm.per_layer`): the batch rows'
/// host-table rows (uploaded as `table_source`, converted to `table`) and
/// the embedding's projection to `layers · width` channels, combined by
/// `per_layer_inputs` into every block's per-layer input.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PerLayerEntryBinding {
    pub hidden: u64,
    pub layers: u64,
    pub width: u64,
    pub table_source: Element,
    pub table: Element,
    pub projection: Element,
    pub norm: Element,
    pub activation: Element,
}

/// An n-gram input sublayer (`operators::ngram`): its rows per position
/// (`ngram_rows`), read from its stored table's slots, resident as `table`
/// (`stored_rows`), projected to the key and value rows, gated into the
/// streams (`ngram_gate`), then added (`ngram_add`) or convolved over its
/// window (`ngram_inject`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NGramBinding {
    pub hidden: u64,
    pub streams: u64,
    /// The row rule's form, which `ngram_rows` specializes on.
    pub rule: NGramRowRule,
    /// Each gathered row's width.
    pub width: u64,
    pub gate: NGramGateForm,
    /// The convolution's, when the input mixes its gated value.
    pub convolution: Option<NGramTaps>,
    pub table: Element,
    pub key: Element,
    pub value: Element,
    /// The gate's weights' and the convolution norm's.
    pub norm: Element,
    pub activation: Element,
    /// Active input basis when either `key` or `value` is a trellis weight.
    pub input_basis: Option<magnitude_family_contracts::InputBasis>,
}

/// The form of an n-gram input's row rule (`NGramHash`): the one owner of
/// `ngram_rows`'s statics, which every backend specializes on a subset of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NGramRowRule {
    /// Predecessors the rule reads (C): its orders are 2..=C + 1.
    pub context: u64,
    /// Rows gathered per order (P).
    pub heads_per_order: u64,
    /// The token map's entries (V), 0 where tokens hash as themselves.
    pub mapped: u64,
    /// Boundary tokens (NB): 1 where one cuts the lookback, else 0.
    pub boundaries: u64,
    /// Blocking media mask (NM): 1 when vision is attached and media rows block
    /// lookback and zero their gate (`NGramMedia::Blocking`), else 0.
    pub media_blocking: u64,
}

impl NGramRowRule {
    pub fn of(hash: &magnitude_family_contracts::NGramHash, vision: bool) -> Self {
        Self {
            context: hash.context,
            heads_per_order: hash.heads_per_order,
            mapped: hash.token_map.as_ref().map_or(0, |map| map.len() as u64),
            boundaries: u64::from(hash.boundary.is_some()),
            media_blocking: u64::from(
                vision && hash.media == magnitude_family_contracts::NGramMedia::Blocking,
            ),
        }
    }

    /// `ngram_rows`'s statics.
    pub fn statics(self) -> [(&'static str, u64); 5] {
        [
            ("C", self.context),
            ("P", self.heads_per_order),
            ("V", self.mapped),
            ("NB", self.boundaries),
            ("NM", self.media_blocking),
        ]
    }
}

/// The weights `ngram_gate` weighs its product by: the key and query norms,
/// or their stored product alone (its `PR` form).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NGramGateForm {
    Norms,
    Product,
}

impl NGramGateForm {
    /// `ngram_gate`'s `PR`.
    pub fn product(self) -> u64 {
        match self {
            Self::Norms => 0,
            Self::Product => 1,
        }
    }
}

/// An n-gram convolution's taps (K) and their dilation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NGramTaps {
    pub kernel: u64,
    pub dilation: u64,
}

impl NGramTaps {
    /// The window rows before a state: `dilation (kernel - 1)`.
    pub fn reach(self) -> u64 {
        self.dilation * (self.kernel - 1)
    }
}

impl NGramBinding {
    /// Rows gathered per position.
    pub fn heads(&self) -> u64 {
        self.rule.context * self.rule.heads_per_order
    }

    /// The width of a position's gathered rows.
    pub fn embedding(&self) -> u64 {
        self.heads() * self.width
    }

    /// The streams' channels, `S * H`.
    pub fn channels(&self) -> u64 {
        self.streams * self.hidden
    }

    /// Its bank components: under a convolution its window, then its token
    /// window.
    pub fn bank_components(&self) -> usize {
        1 + usize::from(self.convolution.is_some())
    }
}

/// A block's per-layer input sublayer: `per_layer_gate` over its layer's
/// slice, `project_rows` back to the hidden width, and its post-norm tail.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PerLayerBinding {
    pub hidden: u64,
    pub layers: u64,
    pub width: u64,
    pub gate: Element,
    pub projection: Element,
    pub activation: Element,
    /// Always a post-norm tail.
    pub tail: SublayerTail,
}

/// The extent of a stored tensor a weight reads: the tensor's name and
/// the row ranges it slices (`ImportTransform::Rows`), so the disjoint
/// slices of one fused tensor are distinct extents whose bytes sum to the
/// tensor's, and roles reading the same rows (a tied table and head) are
/// one. `record_stored_extent` debug-asserts that a tensor's extents are
/// disjoint, so a whole read beside a slice, or overlapping slices, cannot
/// silently overcount.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct StoredExtent<'a> {
    name: &'a str,
    rows: Vec<(u64, u64)>,
}

impl<'a> StoredExtent<'a> {
    pub(crate) fn of(descriptor: &'a WeightDescriptor) -> Self {
        let rows = descriptor
            .transforms
            .iter()
            .filter_map(|transform| match transform {
                ImportTransform::Rows(range) => Some((range.start, range.rows)),
                _ => None,
            })
            .collect();
        Self { name: descriptor.name.as_str(), rows }
    }

    /// Whether two extents of one tensor would double-count stored bytes: a
    /// whole-tensor read (`rows` empty) beside a slice, or two slices whose
    /// row ranges overlap. Identical extents (tied roles, the same slice
    /// twice) do not conflict: the placement counts them once.
    fn conflicts_with(&self, other: &Self) -> bool {
        // Identical extents are one key (tied roles, the same slice twice)
        // and must not fire the overcount assert.
        if self == other || self.name != other.name {
            return false;
        }
        if self.rows.is_empty() || other.rows.is_empty() {
            return true;
        }
        self.rows.iter().any(|&(start, rows)| {
            let end = start.saturating_add(rows);
            other.rows.iter().any(|&(other_start, other_rows)| {
                let other_end = other_start.saturating_add(other_rows);
                start < other_end && other_start < end
            })
        })
    }
}

/// Insert `descriptor`'s stored extent into `counted`. In debug builds,
/// assert that this tensor's recorded extents are disjoint: a whole-tensor
/// read beside a slice, or overlapping slices, would silently overcount.
fn record_stored_extent<'a>(
    counted: &mut FxHashSet<(ArtifactComponent, StoredExtent<'a>)>,
    component: ArtifactComponent,
    descriptor: &'a WeightDescriptor,
) -> bool {
    let extent = StoredExtent::of(descriptor);
    debug_assert!(
        counted
            .iter()
            .all(|(seen_component, seen)| *seen_component != component || !seen.conflicts_with(&extent)),
        "weight placement would overcount stored tensor '{}' if a whole read shares it with a slice, or if slices overlap",
        extent.name
    );
    counted.insert((component, extent))
}

#[cfg(test)]
mod stored_extent_tests {
    use super::StoredExtent;

    fn extent(name: &str, rows: Vec<(u64, u64)>) -> StoredExtent<'_> {
        StoredExtent { name, rows }
    }

    #[test]
    fn disjoint_halves_do_not_conflict() {
        let gate = extent("ffn_gate_up_exps", vec![(0, 1408)]);
        let up = extent("ffn_gate_up_exps", vec![(1408, 1408)]);
        assert!(!gate.conflicts_with(&up));
        assert!(!up.conflicts_with(&gate));
    }

    #[test]
    fn adjacent_slices_do_not_conflict() {
        let first = extent("t", vec![(0, 100)]);
        let second = extent("t", vec![(100, 100)]);
        assert!(!first.conflicts_with(&second));
    }

    #[test]
    fn overlapping_slices_conflict() {
        let first = extent("t", vec![(0, 100)]);
        let second = extent("t", vec![(50, 100)]);
        assert!(first.conflicts_with(&second));
        assert!(second.conflicts_with(&first));
    }

    #[test]
    fn a_whole_tensor_and_a_slice_conflict() {
        let whole = extent("t", vec![]);
        let slice = extent("t", vec![(0, 100)]);
        assert!(whole.conflicts_with(&slice));
        assert!(slice.conflicts_with(&whole));
    }

    #[test]
    fn identical_extents_do_not_conflict() {
        let slice = extent("t", vec![(0, 100)]);
        assert!(!slice.conflicts_with(&extent("t", vec![(0, 100)])));
        let whole = extent("t", vec![]);
        assert!(!whole.conflicts_with(&extent("t", vec![])));
    }

    #[test]
    fn different_names_do_not_conflict() {
        let first = extent("a", vec![(0, 100)]);
        let second = extent("b", vec![(0, 50)]);
        assert!(!first.conflicts_with(&second));
    }
}

/// A host-resident gathered table (model-family plan §3.7): read by row
/// gather from its artifact and never a device weight. Each step uploads the
/// batch rows' `source` rows, which the graph converts to `resident` rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostTablePlan {
    pub role: WeightRole,
    pub component: ArtifactComponent,
    pub descriptor: WeightDescriptor,
    /// `[rows, columns]`.
    pub shape: Vec<u64>,
    pub source: Element,
    pub resident: Element,
    /// The table's bytes: its claim in the system-RAM domain.
    pub bytes: u64,
    /// The most rows one step gathers: its launch's row class.
    pub step_rows: u64,
}

impl HostTablePlan {
    pub fn columns(&self) -> u64 {
        self.shape[1]
    }
}

/// Name-indexed view over a component's stored tensors, preserving
/// first-match lookup semantics.
struct TensorIndex<'a>(FxHashMap<&'a str, &'a TensorDescriptor>);

impl<'a> TensorIndex<'a> {
    fn new(tensors: &'a [TensorDescriptor]) -> Self {
        let mut by_name = fx_map_with_capacity(tensors.len());
        for tensor in tensors {
            by_name.entry(tensor.name.as_str()).or_insert(tensor);
        }
        Self(by_name)
    }

    fn get(&self, name: &str) -> Option<&'a TensorDescriptor> {
        self.0.get(name).copied()
    }
}

/// Plan the host table `descriptor` names: a stored `[rows, columns]`
/// matrix without import transforms, in a source encoding whose rows the
/// backend layout can convert on the device.
fn host_table(
    inventory: &TensorIndex<'_>,
    component: ArtifactComponent,
    role: WeightRole,
    descriptor: &WeightDescriptor,
    form: ResidentForm,
    step_rows: u64,
) -> Result<HostTablePlan, String> {
    let stored = inventory.get(&descriptor.name).ok_or_else(|| {
        format!(
            "host table {:?} is absent from its component",
            descriptor.name
        )
    })?;
    if !descriptor.transforms.is_empty() || stored.shape != descriptor.shape {
        return Err(format!(
            "host table {:?} must be the stored matrix itself",
            descriptor.name
        ));
    }
    let [rows, width] = stored.shape[..] else {
        return Err(format!("host table {:?} is not a matrix", descriptor.name));
    };
    if rows == 0 || width == 0 {
        return Err(format!(
            "host table {:?} has a zero dimension: {:?}",
            descriptor.name, stored.shape
        ));
    }
    let source = source_element(stored.encoding, width)
        .ok_or_else(|| format!("unsupported source encoding {:?}", stored.encoding))?;
    let resident = resident_element(
        stored.encoding,
        crate::import_transforms::scaled_activations(descriptor),
        width,
        form.activation,
        form.layout,
    )
    .ok_or_else(|| {
        format!(
            "{:?} has no resident form in the `{}` layout",
            stored.encoding,
            form.layout.as_str()
        )
    })?;
    let bytes = representation_bytes(source, &stored.shape)?;
    if bytes != stored.nbytes {
        return Err(format!(
            "host table {:?} stores {} bytes, but its {:?} shape {:?} is {bytes}",
            descriptor.name, stored.nbytes, stored.encoding, stored.shape
        ));
    }
    Ok(HostTablePlan {
        role,
        component,
        descriptor: descriptor.clone(),
        shape: stored.shape.clone(),
        source,
        resident,
        bytes,
        step_rows,
    })
}

/// Whether every reader of a weight of `kind` gathers it by row index: a
/// gathered table, which is streamed where it can be.
fn gathered_table(kind: WeightKind) -> bool {
    matches!(kind, WeightKind::Embedding | WeightKind::NGramTable)
}

/// Plan the weights of one component's roles. A gathered table whose stored
/// tensor no other of these roles reads is planned streamed
/// (`push_gathered_table`), unless `read_whole_embeddings` keeps embedding
/// tables whole (for zero-round-trip chained drafting or Metal `Layout::Rows32`
/// where a zero-overlap `landed_read` would cut a micro command buffer inside
/// `Entry`) or a tied output projection reads the whole table.
#[allow(clippy::too_many_arguments)]
fn push_weights(
    out: &mut Vec<WeightPlan>,
    inventory: &TensorIndex<'_>,
    component: ArtifactComponent,
    weights: Vec<(WeightRole, &WeightDescriptor)>,
    form: ResidentForm,
    reads: TableReads,
    read_whole_embeddings: bool,
    mut streamed_embedding_fallback: Option<&mut Option<WeightPlan>>,
) -> Result<(), String> {
    out.reserve(weights.len());
    for (role, descriptor) in &weights {
        if gathered_table(role.kind) {
            let shared_with_other = weights
                .iter()
                .any(|(other, stored)| other != role && stored.name == descriptor.name);
            let read_whole =
                (role.kind == WeightKind::Embedding && read_whole_embeddings) || shared_with_other;
            let fallback = if !shared_with_other
                && *role
                    == (WeightRole {
                        scope: WeightScope::Target,
                        kind: WeightKind::Embedding,
                    }) {
                streamed_embedding_fallback.as_deref_mut()
            } else {
                None
            };
            push_gathered_table(
                out,
                inventory,
                component,
                *role,
                descriptor,
                form,
                read_whole,
                reads,
                fallback,
            )?;
        } else {
            push_weight(
                out, inventory, component, role.scope, role.kind, descriptor, form,
            )?;
        }
    }
    Ok(())
}

/// Plan a gathered table: a weight its readers gather by row index
/// (`device_table`). It is streamed, the device holding slots for
/// `STREAMED_TABLE_ROWS` of its rows, unless:
/// - a reader reads it whole (`read_whole`);
/// - it has no more rows than that;
/// - its rows are not whole tiles of the streamed layout;
/// - its rows do not reach the device as stored (the host prepares them, or
///   a second-level scale accompanies them).
///
/// Then it is planned as any weight is. An n-gram table is a stored table
/// instead (`push_stored_table`). A streamed table stages for the load's
/// flights and holds landing slots after its slots for the most rows one
/// of its reads of rows the device selects names (`StreamedRows::
/// landing_rows`), whole tiles of them (`reads`).
#[allow(clippy::too_many_arguments)]
fn push_gathered_table(
    out: &mut Vec<WeightPlan>,
    inventory: &TensorIndex<'_>,
    component: ArtifactComponent,
    role: WeightRole,
    descriptor: &WeightDescriptor,
    form: ResidentForm,
    read_whole: bool,
    reads: TableReads,
    streamed_fallback: Option<&mut Option<WeightPlan>>,
) -> Result<(), String> {
    if role.kind == WeightKind::NGramTable {
        return push_stored_table(out, inventory, component, role, descriptor, form);
    }
    let plan = |form| {
        let mut planned = Vec::with_capacity(1);
        push_weight(
            &mut planned,
            inventory,
            component,
            role.scope,
            role.kind,
            descriptor,
            form,
        )?;
        Ok::<_, String>(planned.remove(0))
    };
    let mut streamed = plan(ResidentForm {
        layout: streamed_layout(form.layout),
        ..form
    })?;
    let tile = streamed.resident.tile_rows();
    let slots = STREAMED_TABLE_ROWS - STREAMED_TABLE_ROWS % tile;
    let table_rows = streamed.shape[0];
    let streamable = slots > 0
        && slots < table_rows
        && table_rows % tile == 0
        && !streamed.host_prepared()
        && !streamed.placed_on_host()
        && streamed.scale.is_none();
    if !streamable || (read_whole && streamed_fallback.is_none()) {
        out.push(plan(form)?);
        return Ok(());
    }
    streamed.shape[0] = slots;
    // A streamed table is read by row, never through a packed projection.
    streamed.bound = 0;
    // The load uploads the rows that fill the slots; nothing more of the
    // table is ever uploaded at once.
    streamed.source_bytes = representation_bytes(streamed.upload, &streamed.shape)?;
    let landing_rows = reads.selected_rows.div_ceil(tile) * tile;
    streamed.shape[0] = slots + landing_rows;
    streamed.resident_bytes = representation_bytes(streamed.resident, &streamed.shape)?;
    streamed.holding = Holding::Streamed(StreamedRows {
        table_rows,
        // The largest step any backend admits, each row of which may bring
        // its tile.
        staging_rows: slots.min(magnitude_batching::MAX_CLASS_ROWS as u64 * tile),
        landing_rows,
        directory: DirectoryForm::of(table_rows, slots),
        fill: TableFill::Imported(reads.flights),
    });
    if read_whole {
        if let Some(slot) = streamed_fallback {
            *slot = Some(streamed);
        }
        out.push(plan(form)?);
        return Ok(());
    }
    out.push(streamed);
    Ok(())
}

/// What a load's streamed tables stage and land: the flights their stagings
/// serve, and the most rows one read of rows the device selects names
/// (`selected_read_rows`).
#[derive(Clone, Copy)]
struct TableReads {
    flights: TableFlights,
    selected_rows: u64,
}

/// The most table rows one read of rows the device selects names in a load
/// of `limits` drafting by `method`: a target step of selected tokens, in
/// the row class of the selection bound; an MTP head's chained pass, a
/// token per slot of a drafting class; a LiLiCorr corrector, its `top_k`
/// candidates of every mask row of every slot of a drafting class.
fn selected_read_rows(
    definition: &ModelDefinition,
    method: super::PlannedMethod,
    limits: super::ResourceLimits,
) -> Result<u64, String> {
    let class = |rows: usize| {
        magnitude_batching::row_class(rows)
            .map(|class| class as u64)
            .ok_or_else(|| format!("{rows} selected rows have no row class"))
    };
    let target = class(limits.max_selected_rows)?;
    let drafter = match (method, &definition.draft) {
        (super::PlannedMethod::Mtp { .. }, _) => class(limits.max_drafting_slots)?,
        (super::PlannedMethod::DFlash { .. }, Some(draft)) => match &draft.method {
            magnitude_family_contracts::DraftMethod::LiLiCorr { corrector } => {
                class(limits.max_drafting_slots)? * draft.max_proposals() * corrector.top_k
            }
            _ => 0,
        },
        _ => 0,
    };
    Ok(target.max(drafter))
}

/// The byte budget of an n-gram table's slots, in its rows as stored: the
/// rows its hit rate plateaus at (2.9 M; 253 MiB of IQ4_NL rows as stored).
/// The slots hold the rows resident, so they are the budget over a resident
/// row's bytes (`push_stored_table`).
pub const NGRAM_TABLE_STORED_ROWS: u64 = 180 * 16_384;

/// Plan an n-gram table (`TableFill::Stored`): resident as any weight is, in
/// the streamed layout (`streamed_layout`), in slots holding the bytes of
/// `NGRAM_TABLE_STORED_ROWS` of its rows as stored (all of them, of a table
/// of no more), which the host converts from the artifact's rows
/// (`stored_table::row_conversion`) and writes, and a directory of the form
/// the plan picks (`DirectoryForm::of`). A row as stored is a range of each
/// of its row tensors (`import_transforms::row_tensors`), in any of the
/// component's files, which the importer's own transforms assemble
/// (`stored_row_ranges`). A table with rows past I32, without a host row
/// conversion into its resident representation, or with a transform that
/// acts across rows is refused. The slots, `[records, rows, width]` (one
/// record of them here), are the weight's shape and resident bytes; the load
/// uploads nothing.
fn push_stored_table(
    out: &mut Vec<WeightPlan>,
    inventory: &TensorIndex<'_>,
    component: ArtifactComponent,
    role: WeightRole,
    descriptor: &WeightDescriptor,
    form: ResidentForm,
) -> Result<(), String> {
    let refused = |reason: &str| {
        format!(
            "n-gram table {:?} cannot be a stored table: {reason}",
            descriptor.name
        )
    };
    let stored = inventory.get(&descriptor.name).ok_or_else(|| {
        format!(
            "n-gram table {:?} is absent from its component",
            descriptor.name
        )
    })?;
    let [table_rows, width] = stored.shape[..] else {
        return Err(refused("it is not a matrix"));
    };
    if table_rows == 0 || width == 0 {
        return Err(refused("it has a zero dimension"));
    }
    // Its own rows, each with its own row of block scales at most: each row
    // as stored is then its tensors' ranges of that row alone.
    let within_rows = match &descriptor.transforms[..] {
        [] => true,
        [ImportTransform::ScaleBlocks { tile, .. }] => tile[0] == 1,
        _ => false,
    };
    if !within_rows || stored.shape != descriptor.shape {
        return Err(refused("it is not the stored matrix itself, under a scale grid of its rows at most"));
    }
    if table_rows > i32::MAX as u64 {
        return Err(refused("its rows exceed I32"));
    }
    let mut planned = Vec::with_capacity(1);
    push_weight(
        &mut planned,
        inventory,
        component,
        role.scope,
        role.kind,
        descriptor,
        ResidentForm {
            layout: streamed_layout(form.layout),
            ..form
        },
    )?;
    let mut table = planned.remove(0);
    if crate::stored_table::row_conversion(table.upload, table.resident).is_none() {
        return Err(refused(&format!(
            "the host has no row conversion of {} into {}",
            table.upload.name(),
            table.resident.name()
        )));
    }
    let tensors = crate::import_transforms::row_tensors(descriptor)
        .into_iter()
        .map(|name| {
            inventory
                .get(name)
                .map(|tensor| (tensor.name.as_str(), tensor.nbytes))
                .ok_or_else(|| refused(&format!("its row tensor {name:?} is absent from its component")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    stored_row_ranges(&tensors, table_rows, representation_bytes(table.upload, &[1, width])?).map_err(|error| refused(&error))?;
    let budget = representation_bytes(table.upload, &[NGRAM_TABLE_STORED_ROWS, width])?;
    let slots = (budget / representation_bytes(table.resident, &[1, width])?).min(table_rows);
    // One record of every slot; a bank holding the table records them in
    // the units it commits (`BankTable::of`).
    table.shape = vec![1, slots, width];
    table.resident_bytes = representation_bytes(table.resident, &table.shape)?;
    table.source_bytes = 0;
    // A stored table is read by row, never through a packed projection.
    table.bound = 0;
    table.holding = Holding::Streamed(StreamedRows {
        table_rows,
        staging_rows: 0,
        landing_rows: 0,
        directory: DirectoryForm::of(table_rows, slots),
        fill: TableFill::Stored,
    });
    out.push(table);
    Ok(())
}

/// The bytes of each range of a stored table's row: `tensors`, its row
/// tensors (`import_transforms::row_tensors`) with their stored bytes, each
/// whole ranges of the table's `rows`, which together hold one row as
/// stored, `row_bytes` (the importer's assembly moves every byte, adding
/// none). The planner and the importer each take a table's ranges from this.
pub(crate) fn stored_row_ranges(tensors: &[(&str, u64)], rows: u64, row_bytes: u64) -> Result<Vec<u64>, String> {
    if rows == 0 || row_bytes == 0 {
        return Err(format!("stored table has zero dimension (rows={rows}, row_bytes={row_bytes})"));
    }
    let ranges = tensors
        .iter()
        .map(|&(name, bytes)| match bytes % rows {
            0 => Ok(bytes / rows),
            _ => Err(format!("{name:?}'s {bytes} bytes are not {rows} rows")),
        })
        .collect::<Result<Vec<_>, _>>()?;
    if ranges.iter().try_fold(0u64, |acc, &r| acc.checked_add(r)) != Some(row_bytes) {
        return Err(format!("ranges of {ranges:?} bytes are not a row of {row_bytes} as stored"));
    }
    Ok(ranges)
}

fn push_weight(
    out: &mut Vec<WeightPlan>,
    inventory: &TensorIndex<'_>,
    component: ArtifactComponent,
    scope: WeightScope,
    kind: WeightKind,
    descriptor: &WeightDescriptor,
    form: ResidentForm,
) -> Result<(), String> {
    let stored = inventory.get(&descriptor.name).ok_or_else(|| {
        format!(
            "planned weight {:?} is absent from its component",
            descriptor.name
        )
    })?;
    let width = stored.shape.last().copied().unwrap_or(1);
    let scales = crate::import_transforms::stored_scales(descriptor);
    let source = scaled_source_element(stored.encoding, scales, width).ok_or_else(|| match scales {
        // A file's grid is read only under a tile some source registers.
        GgufScales::Grid(grid) if !Grid::REGISTERED.contains(&grid) => format!(
            "weight {:?}: its {} scale grid tiles it by {:?}, under which no source is \
             registered",
            descriptor.name,
            grid.scale.name(),
            grid.tile
        ),
        _ => format!(
            "weight {:?}: unsupported source encoding {:?} with {scales:?} scales",
            descriptor.name, stored.encoding
        ),
    })?;
    // The logical shape the importer's exact transforms make of the stored
    // tensor (the stored shape when there are none).
    let logical = crate::import_transforms::admit(descriptor, &stored.shape, source)?;
    let role = WeightRole { scope, kind };
    // Projector weights keep their stored dense element: the vision kernels
    // read f32, f16 and bf16 matrices and vectors directly, and converting
    // f16 matrices or f32 biases to the activation dtype only loses bits.
    // A role its kernel reads in F32 alone (`is_fixed_dense_role`) is F32.
    let stored_dense = source.dtype();
    let fixed_dense = operators::is_fixed_dense_weight(kind, descriptor);
    let dense_resident = match (role.kind, stored_dense) {
        (WeightKind::Vision(_), Some(dtype)) if !fixed_dense => dtype,
        _ => operators::resident_dtype_for(kind, descriptor, form.activation),
    };
    // Quantized vision linear weights stay packed in the backend's native
    // projection layout whenever `vision_linear` admits them (`operands(W) == 0`,
    // no second-level scale port, CUDA's 64-column / 2-row packed GEMM
    // alignment under `Layout::Mma16`) and the packed physical footprint is
    // strictly smaller than dense storage (preventing tile-padding inflation on
    // tiny matrices such as 8-row Metal `Rows32` tiles). All other quantized
    // vision roles (patch frames, position tables, norms, biases) and fixed-F32
    // roles are host-dequantized to F32 and imported dense into `dense_resident`.
    let packed_vision_linear = if stored_dense.is_none()
        && matches!(
            role.kind,
            WeightKind::Vision(VisionWeight::Linear {
                part: LinearPart::Weight,
                ..
            })
        )
        && crate::import_transforms::scale_tensor(descriptor).is_none()
        && resident_activations(role.kind, descriptor) == ScaledActivations::Rounded
        && matches!(
            form.layout,
            Layout::Mma16 | Layout::Rows32 | Layout::Rows16 | Layout::Rows8
        )
        && matches!(
            logical.as_slice(),
            &[n, k]
                if n > 0
                    && k > 0
                    && (form.layout != Layout::Mma16
                        || (k.is_multiple_of(64) && n.is_multiple_of(2)))
        )
    {
        resident_storage(
            source,
            ScaledActivations::Rounded,
            dense_resident,
            form.layout,
        )
        .filter(|&packed| {
            let dense_bytes = representation_bytes(Element::dense(dense_resident), &logical).ok();
            let packed_bytes = representation_bytes(packed, &logical).ok();
            matches!((packed_bytes, dense_bytes), (Some(p), Some(d)) if p < d)
        })
    } else {
        None
    };
    let (upload, resident) = if crate::import_transforms::produces_f32(descriptor) {
        (Element::f32(), Element::dense(dense_resident))
    } else if let Some(packed) = packed_vision_linear {
        (source, packed)
    } else if stored_dense.is_none()
        && (fixed_dense || matches!(role.kind, WeightKind::Vision(_)))
    {
        if value_packets(source).is_none() {
            return Err(format!(
                "weight {:?}: {} has no packet representation for host dequantization",
                descriptor.name,
                source.name(),
            ));
        }
        (Element::f32(), Element::dense(dense_resident))
    } else {
        (
            source,
            resident_storage(
                source,
                resident_activations(role.kind, descriptor),
                dense_resident,
                form.layout,
            )
            .ok_or_else(|| {
                format!(
                    "weight {:?}: {} has no resident form in the `{}` layout",
                    descriptor.name,
                    source.name(),
                    form.layout.as_str()
                )
            })?,
        )
    };
    // The bytes a tensor of the weight stores: its source's, or under a grid
    // of block scales its codes', one block of its encoding a value; and
    // under a grid (the binder's, `Tensors::companion_scale`) the source is
    // the codes and the grid planar, every byte of each as stored.
    let stores = |tensor: &TensorDescriptor, grid: Option<&str>| -> Result<(), String> {
        let source_bytes = match scales {
            GgufScales::Own => representation_bytes(source, &tensor.shape)?,
            GgufScales::Grid(_) => elements(&tensor.shape)
                .and_then(|values| values.checked_mul(tensor.encoding.block_bytes()))
                .ok_or("a weight's byte count overflows")?,
        };
        if source_bytes != tensor.nbytes {
            return Err(format!(
                "weight {:?} ({role:?}) stores {} bytes, but its {:?} shape {:?} is {source_bytes}",
                tensor.name, tensor.nbytes, tensor.encoding, tensor.shape
            ));
        }
        if let Some(name) = grid {
            let grid = inventory
                .get(name)
                .ok_or_else(|| format!("weight {:?}: its scale grid {name:?} is absent from its component", tensor.name))?;
            let planar = representation_bytes(source, &tensor.shape)?;
            if tensor.nbytes.checked_add(grid.nbytes) != Some(planar) {
                return Err(format!(
                    "weight {:?} ({role:?}) stores {} bytes of codes and its grid {name:?} {}, but \
                     its {} source of shape {:?} is {planar}",
                    tensor.name,
                    tensor.nbytes,
                    grid.nbytes,
                    source.name(),
                    tensor.shape
                ));
            }
        }
        Ok(())
    };
    stores(stored, crate::import_transforms::grid(descriptor).map(|(name, _)| name))?;
    if let Some(companion_name) = crate::import_transforms::companion_sigmoid(descriptor) {
        let companion = inventory.get(companion_name).ok_or_else(|| {
            format!(
                "weight {:?}: its companion sigmoid tensor {companion_name:?} is absent from its component",
                descriptor.name
            )
        })?;
        let companion_element = match companion.encoding {
            Encoding::F32 => Element::f32(),
            Encoding::F16 => Element::f16(),
            Encoding::BF16 => Element::bf16(),
            encoding => {
                return Err(format!(
                    "weight {:?}: companion sigmoid tensor {companion_name:?} has non-dense encoding {encoding:?}",
                    descriptor.name
                ));
            }
        };
        let companion_matches = match (logical.as_slice(), companion.shape.as_slice()) {
            ([h], [c]) | ([h], [1, c]) | ([h], [c, 1]) => c == h,
            _ => false,
        };
        if !companion_matches {
            return Err(format!(
                "weight {:?}: companion sigmoid tensor {companion_name:?} has shape {:?}, expected {logical:?}",
                descriptor.name, companion.shape
            ));
        }
        let expected_bytes = representation_bytes(companion_element, &companion.shape)?;
        if companion.nbytes != expected_bytes {
            return Err(format!(
                "weight {:?}: companion sigmoid tensor {companion_name:?} stores {} bytes, expected {expected_bytes}",
                descriptor.name, companion.nbytes
            ));
        }
    }
    // Each part the weight appends is stored as its tensor is and read as
    // it is, to its rows (`ImportTransform::AppendRows`, of a matrix or
    // vector, admitted above).
    let appended = crate::import_transforms::appended(descriptor);
    if !appended.is_empty() {
        let mut read = crate::import_transforms::read_part(descriptor, &stored.shape)?;
        for part in appended {
            let tensor = inventory
                .get(&part.tensor)
                .ok_or_else(|| format!("part {:?} of {:?} is absent from its component", part.tensor, descriptor.name))?;
            read[0] = part.rows;
            let part_read = crate::import_transforms::read_part(descriptor, &tensor.shape);
            if tensor.encoding != stored.encoding || part_read.as_ref() != Ok(&read) {
                return Err(format!(
                    "part {:?} of {:?} is {:?} {:?}, not read as its tensor is to {:?} {read:?}",
                    part.tensor, descriptor.name, tensor.encoding, tensor.shape, stored.encoding
                ));
            }
            stores(tensor, part.grid.as_deref())?;
        }
    }
    let own_stored_shape = scales == GgufScales::Own && logical == stored.shape;
    let resident_bytes = if own_stored_shape && resident == source {
        stored.nbytes
    } else {
        representation_bytes(resident, &logical)?
    };
    let scale = weight_scale(inventory, descriptor, &logical, role.kind)?;
    if scale.is_some() && upload != source {
        return Err(format!(
            "weight {:?} ({role:?}) is dequantized for dense kernels, which have no \
             accumulator-scale port for its second-level scale",
            descriptor.name
        ));
    }
    // The bytes the importer uploads: the transformed source, in the
    // upload representation.
    let source_bytes = if upload == resident {
        resident_bytes
    } else if own_stored_shape && upload == source {
        stored.nbytes
    } else {
        representation_bytes(upload, &logical)?
    };
    // The import makes the bound: a weight the host places has none, and
    // vision projections have no packing-bound port.
    let bound = if descriptor.progressive().is_none()
        && !matches!(role.kind, WeightKind::Vision(_))
    {
        packing_bound(resident, &logical)
    } else {
        0
    };
    out.push(WeightPlan {
        role,
        component,
        source,
        upload,
        resident,
        shape: logical,
        descriptor: descriptor.clone(),
        source_bytes,
        resident_bytes,
        scale,
        bound,
        holding: Holding::Whole,
        slice: crate::mesh::AxisSlice::Full,
    });
    Ok(())
}

/// The resident second-level scale of a weight whose transforms name
/// `ScaleByTensor` (`<stem>.scale` F32 `[1]`/`[E]`) and/or `ScaleByRow`
/// (`<stem>.row_scale` F16 `[N]`/`[E, N]`).
fn weight_scale(
    inventory: &TensorIndex<'_>,
    descriptor: &WeightDescriptor,
    logical: &[u64],
    kind: WeightKind,
) -> Result<Option<WeightScalePlan>, String> {
    let tensor = crate::import_transforms::scale_tensor(descriptor);
    let row_tensor = crate::import_transforms::row_scale_tensor(descriptor);
    if tensor.is_none() && row_tensor.is_none() {
        return Ok(None);
    }
    let (stacked, matrices, logical_rows) = match logical {
        [stack, rows, _] => (true, *stack, *rows),
        [rows, _] => (false, 1, *rows),
        _ => {
            return Err(format!(
                "second-level scale scales {:?}, which is not a matrix or a stack of matrices",
                descriptor.name
            ));
        }
    };
    let stored_extent = if let Some(tensor) = tensor {
        let stored = inventory.get(tensor).ok_or_else(|| {
            format!(
                "second-level scale {tensor:?} of {:?} is absent from its component",
                descriptor.name
            )
        })?;
        let [extent] = stored.shape[..] else {
            return Err(format!(
                "second-level scale {tensor:?} of {:?} has shape {:?}, not [1] or [{matrices}]",
                descriptor.name, stored.shape
            ));
        };
        if stored.encoding != Encoding::F32 || !(extent == 1 || extent == matrices) {
            return Err(format!(
                "second-level scale {tensor:?} of {:?} is {:?} {:?}, not F32 [1] or [{matrices}]",
                descriptor.name, stored.encoding, stored.shape
            ));
        }
        if representation_bytes(Element::f32(), &stored.shape)? != stored.nbytes {
            return Err(format!(
                "second-level scale {tensor:?} stores {} bytes for its shape {:?}",
                stored.nbytes, stored.shape
            ));
        }
        extent
    } else {
        0
    };
    let row_offset = crate::import_transforms::row_scale_offset(descriptor);
    let row_permutation = if row_tensor.is_some() {
        crate::import_transforms::row_scale_permutation(descriptor)
    } else {
        Vec::new()
    };
    let (stored_rows, rows) = if let Some(row_tensor) = row_tensor {
        let stored = inventory.get(row_tensor).ok_or_else(|| {
            format!(
                "per-row scale {row_tensor:?} of {:?} is absent from its component",
                descriptor.name
            )
        })?;
        let (scale_matrices, full_rows) = match (stacked, stored.shape.as_slice()) {
            (true, &[m, r]) => (m, r),
            (false, &[r]) => (1, r),
            _ => {
                return Err(format!(
                    "per-row scale {row_tensor:?} of {:?} has shape {:?}, incompatible with {logical:?}",
                    descriptor.name, stored.shape
                ));
            }
        };
        if stored.encoding != Encoding::F16
            || scale_matrices != matrices
            || row_offset.checked_add(logical_rows).is_none_or(|end| end > full_rows)
        {
            return Err(format!(
                "per-row scale {row_tensor:?} of {:?} is {:?} {:?}, expected F16 for {logical:?} (offset {row_offset})",
                descriptor.name, stored.encoding, stored.shape
            ));
        }
        if representation_bytes(Element::f16(), &stored.shape)? != stored.nbytes {
            return Err(format!(
                "per-row scale {row_tensor:?} stores {} bytes for its shape {:?}",
                stored.nbytes, stored.shape
            ));
        }
        (full_rows, logical_rows)
    } else {
        (0, 1)
    };
    let folded_per_expert = stacked && kind == WeightKind::ExpertDown && row_tensor.is_none();
    let elems = matrices
        .checked_mul(rows)
        .ok_or_else(|| format!("scale element count overflow for {:?}", descriptor.name))?;
    Ok(Some(WeightScalePlan {
        tensor: tensor.map(str::to_owned),
        stored: stored_extent,
        row_tensor: row_tensor.map(str::to_owned),
        stored_rows,
        row_offset,
        row_permutation,
        stacked,
        folded_per_expert,
        extent: matrices,
        rows,
        resident_bytes: representation_bytes(Element::f32(), &[elems])?,
    }))
}

/// The resident dense element of a role (`operators::resident_dtype`).
pub(super) fn resident_dtype(role: WeightRole, activation: DType) -> DType {
    operators::resident_dtype(role.kind, activation)
}

/// Requantize oversized draft tensors in a draft head or separate drafter
/// (`ExpertGate`, `ExpertUp`, `ExpertDown`, and DSpark `MarkovProjection`
/// stored wider than `gguf_q4_0`, such as `q8_0` or `f16`/`bf16`) to
/// `gguf_q4_0` on import. Because draft tokens are strictly verified proposals
/// (`precision.md` §3), narrowing draft routed layers and the Markov logit
/// projection to 4-bit per-32 symmetric quantization preserves acceptance
/// parity while reclaiming DRAM for the target expert bank and cutting
/// per-step draft bandwidth by up to 3.55x.
fn narrow_head_routed_experts(
    plans: &mut [WeightPlan],
    form: ResidentForm,
    layout: Layout,
) -> Result<(), String> {
    let q4 = crate::shortlist::q4_0_upload_element();
    let Some(resident) = resident_storage(q4, ScaledActivations::Rounded, form.activation, layout) else {
        return Ok(());
    };
    for weight in plans.iter_mut() {
        let eligible = matches!(
            weight.role.kind,
            WeightKind::ExpertGate
                | WeightKind::ExpertUp
                | WeightKind::ExpertDown
                | WeightKind::MarkovProjection
        );
        if !eligible
            || !weight.descriptor.transforms.is_empty()
            || weight.scale.is_some()
            || weight.upload != weight.source
            || weight.holding != Holding::Whole
            || !crate::shortlist::benefits_from_draft_q4_0(weight.source, &weight.shape)
        {
            continue;
        }
        let mut descriptor = WeightDescriptor {
            transforms: vec![ImportTransform::DraftQ4_0],
            ..weight.descriptor.clone()
        };
        let shape =
            crate::import_transforms::admit_transforms(&descriptor, &weight.shape, weight.source)?;
        descriptor.shape = shape.clone();
        let source_bytes = representation_bytes(q4, &shape)?;
        let resident_bytes = representation_bytes(resident, &shape)?;
        let bound = packing_bound(resident, &shape);
        weight.upload = q4;
        weight.resident = resident;
        weight.shape = shape;
        weight.descriptor = descriptor;
        weight.source_bytes = source_bytes;
        weight.resident_bytes = resident_bytes;
        weight.bound = bound;
    }
    Ok(())
}

/// Requantize dense floating-point projections of a separate draft
/// (`DraftSublayer` 2D attention/FFN/convolution projections and `Draft`
/// `SelectorHidden` / `DraftFusion`) to `gguf_q8_0` on import. Because draft
/// tokens are strictly verified proposals (`precision.md` §3), narrowing
/// BF16/F16/F32 draft dense projections to 8-bit per-32 symmetric quantization
/// spends zero target fidelity while nearly halving draft DRAM traffic.
fn narrow_draft_dense_weights(
    plans: &mut [WeightPlan],
    form: ResidentForm,
    layout: Layout,
) -> Result<(), String> {
    let q8 = crate::shortlist::q8_0_upload_element();
    let Some(resident) = resident_storage(q8, ScaledActivations::Rounded, form.activation, layout) else {
        return Ok(());
    };
    for weight in plans.iter_mut() {
        let is_dense_projection = match weight.role.scope {
            WeightScope::DraftSublayer(_) => matches!(
                weight.role.kind,
                WeightKind::Query
                    | WeightKind::Key
                    | WeightKind::Value
                    | WeightKind::AttentionOutput
                    | WeightKind::DenseGate
                    | WeightKind::DenseUp
                    | WeightKind::DenseDown
                    | WeightKind::SharedGate
                    | WeightKind::SharedUp
                    | WeightKind::SharedDown
                    | WeightKind::DraftContextKey
                    | WeightKind::DraftContextValue
                    | WeightKind::ConvolutionProjection
            ),
            WeightScope::Draft => matches!(
                weight.role.kind,
                WeightKind::SelectorHidden | WeightKind::DraftFusion
            ),
            _ => false,
        };
        if !is_dense_projection
            || weight.shape.len() != 2
            || !weight.descriptor.transforms.is_empty()
            || weight.scale.is_some()
            || weight.upload != weight.source
            || weight.holding != Holding::Whole
            || !crate::shortlist::benefits_from_draft_q8_0(weight.source, &weight.shape)
        {
            continue;
        }
        let mut descriptor = WeightDescriptor {
            transforms: vec![ImportTransform::DraftQ8_0],
            ..weight.descriptor.clone()
        };
        let shape =
            crate::import_transforms::admit_transforms(&descriptor, &weight.shape, weight.source)?;
        let resident_bytes = representation_bytes(resident, &shape)?;
        if resident_bytes >= weight.resident_bytes {
            continue;
        }
        descriptor.shape = shape.clone();
        let source_bytes = representation_bytes(q8, &shape)?;
        let bound = packing_bound(resident, &shape);
        weight.upload = q8;
        weight.resident = resident;
        weight.shape = shape;
        weight.descriptor = descriptor;
        weight.source_bytes = source_bytes;
        weight.resident_bytes = resident_bytes;
        weight.bound = bound;
    }
    Ok(())
}

/// Plan a narrow 2-bit coarse shortlist copy of the target's `Output`
/// projection for a causal draft head that projects through the target's
/// full-precision vocabulary table (`VocabularyProjection::Target`,
/// `ProposalReadoutPolicy::Full`).
fn plan_head_shortlist(
    definition: &ModelDefinition,
    head: &magnitude_family_contracts::Head,
    target: &[WeightPlan],
    target_index: &TensorIndex<'_>,
    form: ResidentForm,
    layout: seismic::Layout,
) -> Result<Option<WeightPlan>, String> {
    let Some(block) = head.blocks.first() else {
        return Ok(None);
    };
    if operators::CausalHeadBlock::of(head, block).is_err() {
        return Ok(None);
    }
    plan_target_output_shortlist(
        definition,
        WeightScope::HeadBlock(0),
        target,
        target_index,
        form,
        layout,
    )
}

/// Plan a narrow 2-bit coarse shortlist copy of the target's `Output`
/// projection for a separate draft that shares `Target::Output`
/// (`separate.output.is_none()`).
fn plan_draft_shortlist(
    definition: &ModelDefinition,
    separate: &magnitude_family_contracts::DraftDefinition,
    target: &[WeightPlan],
    target_index: &TensorIndex<'_>,
    form: ResidentForm,
    layout: seismic::Layout,
) -> Result<Option<WeightPlan>, String> {
    if separate.output.is_some()
        || matches!(
            separate.method,
            magnitude_family_contracts::DraftMethod::DSpark {
                markov: magnitude_family_contracts::MarkovHead::RnnHidden(_),
                ..
            }
        )
    {
        return Ok(None);
    }
    plan_target_output_shortlist(
        definition,
        WeightScope::Draft,
        target,
        target_index,
        form,
        layout,
    )
}

/// Shared planner for a narrow 2-bit coarse shortlist copy of `Target::Output`
/// bound at `scope / WeightKind::DraftOutput`. Skipped when the target output
/// is progressive-eligible (`Q8_0` without softcap, which replaces packed
/// `Output` with planes), when the target output is a residual Elastic weight
/// (`el6`/`el8`, which runs zero-VRAM in-place Chunk-0 coarse readout directly
/// over resident `Target::Output`), when the vocabulary is small, or when the
/// target output is already narrow.
fn plan_target_output_shortlist(
    definition: &ModelDefinition,
    scope: WeightScope,
    target: &[WeightPlan],
    target_index: &TensorIndex<'_>,
    form: ResidentForm,
    layout: seismic::Layout,
) -> Result<Option<WeightPlan>, String> {
    let Some(output) = target.iter().find(|weight| {
        weight.role
            == WeightRole {
                scope: WeightScope::Target,
                kind: WeightKind::Output,
            }
    }) else {
        return Ok(None);
    };
    if output.resident.has_trellis_residual() {
        return Ok(None);
    }
    let mut transforms = output.descriptor.transforms.clone();
    transforms.push(ImportTransform::Shortlist);
    let mut descriptor = WeightDescriptor {
        transforms,
        ..output.descriptor.clone()
    };
    if !descriptor.is_shortlist() || output.upload != output.source {
        return Ok(None);
    }
    // Progressive planes replace packed `Target::Output`, leaving no packed
    // table for shortlist exact refinement. Progressive planes are only offered
    // when `Target::Output` has no import transforms (`select`).
    let progressive_eligible = definition.decoder.exit.softcap.is_none_or(|cap| cap == 0.0)
        && output.scale.is_none()
        && output.descriptor.transforms.is_empty()
        && crate::import_transforms::progressive_matrix(
            ProgressiveCodeDepth::Eight,
            &output.shape,
            output.source,
        )
        .is_some();
    if progressive_eligible {
        return Ok(None);
    }
    if !crate::shortlist::benefits_from_shortlist(output.source, &output.shape) {
        return Ok(None);
    }
    let upload = crate::shortlist::upload_element();
    let Some(resident) = resident_storage(upload, ScaledActivations::Rounded, form.activation, layout) else {
        return Ok(None);
    };
    let stored = target_index.get(&output.descriptor.name).ok_or_else(|| {
        format!(
            "target output weight {:?} is missing from the target manifest",
            output.descriptor.name
        )
    })?;
    let shape =
        crate::import_transforms::admit_transforms(&descriptor, &stored.shape, output.source)?;
    descriptor.shape = shape.clone();
    let source_bytes = representation_bytes(upload, &shape)?;
    let resident_bytes = representation_bytes(resident, &shape)?;
    let bound = packing_bound(resident, &shape);
    Ok(Some(WeightPlan {
        role: WeightRole {
            scope,
            kind: WeightKind::DraftOutput,
        },
        component: output.component,
        source: output.source,
        upload,
        resident,
        shape,
        descriptor,
        source_bytes,
        resident_bytes,
        scale: None,
        bound,
        holding: Holding::Whole,
        slice: crate::mesh::AxisSlice::Full,
    }))
}

fn plan_vision(
    inventory: &[TensorDescriptor],
    component: ArtifactComponent,
    vision: &VisionDescription,
    layout: Layout,
) -> Result<Vec<WeightPlan>, String> {
    let form = ResidentForm {
        activation: activation_dtype(vision.activation_dtype),
        layout,
    };
    let index = TensorIndex::new(inventory);
    let mut out = Vec::new();
    for (role, descriptor) in vision.weights() {
        push_weight(
            &mut out, &index, component, role.scope, role.kind, descriptor, form,
        )?;
    }
    Ok(out)
}

/// The planned element of a role an entry binds without an accumulator-scale
/// port: a weight with a second-level scale is refused.
pub(super) fn planned_element(
    plans: &[WeightPlan],
    scope: WeightScope,
    kind: WeightKind,
) -> Result<Element, PlanError> {
    let weight = planned_scalable(plans, scope, kind)?;
    if weight.scale != 0 {
        return Err(PlanError::UnportedScale(WeightRole { scope, kind }));
    }
    Ok(weight.element)
}

/// The planned form of a role an entry binds with an accumulator-scale port.
pub(super) fn planned_readout(
    weights: &[WeightPlan],
    scope: WeightScope,
) -> Result<ReadoutHead, crate::PlanError> {
    let weight = planned_scalable(weights, scope, WeightKind::Output)?;
    Ok(ReadoutHead::Packed {
        weight: weight.element,
        weight_scale: weight.scale,
    })
}

pub(super) fn planned_readout_recipe(
    weights: &[WeightPlan],
    scope: WeightScope,
    choices: &[ReadoutClassChoice],
) -> Result<ReadoutHead, crate::PlanError> {
    let packed = planned_readout(weights, scope)?;
    // Every reader of a scope stored as views reads them.
    if !choices.iter().any(|choice| choice.scope == scope) {
        return Ok(packed);
    }
    if !ProgressivePlane::ALL.into_iter().all(|plane| {
        weights.iter().any(|weight| {
            weight.role
                == WeightRole {
                    scope,
                    kind: WeightKind::OutputPlane(plane),
                }
        })
    }) {
        return Err(PlanError::Topology(
            "qualified readout has no complete resident view",
        ));
    }
    let weight = packed.packed();
    Ok(ReadoutHead::Qualified {
        weight: weight.element,
        weight_scale: weight.scale,
    })
}

#[derive(Clone, Copy)]
struct ProgramPlanLookup {
    load: *const ModelLoadPlan,
    target_ptr: *const WeightPlan,
    target_len: usize,
    head_ptr: *const WeightPlan,
    head_len: usize,
    vision_ptr: *const WeightPlan,
    vision_len: usize,
}

thread_local! {
    static PROGRAM_PLAN_LOOKUP: Cell<Option<ProgramPlanLookup>> = const { Cell::new(None) };
}

struct ProgramPlanLookupGuard {
    prev: Option<ProgramPlanLookup>,
}

impl ProgramPlanLookupGuard {
    fn enter(
        load: &ModelLoadPlan,
        target: &[WeightPlan],
        head: Option<&[WeightPlan]>,
        vision: Option<&[WeightPlan]>,
    ) -> Self {
        let (head_ptr, head_len) = head.map_or((std::ptr::null(), 0), |s| (s.as_ptr(), s.len()));
        let (vision_ptr, vision_len) = vision.map_or((std::ptr::null(), 0), |s| (s.as_ptr(), s.len()));
        let prev = PROGRAM_PLAN_LOOKUP.with(|cell| {
            cell.replace(Some(ProgramPlanLookup {
                load: load as *const ModelLoadPlan,
                target_ptr: target.as_ptr(),
                target_len: target.len(),
                head_ptr,
                head_len,
                vision_ptr,
                vision_len,
            }))
        });
        Self { prev }
    }
}

impl Drop for ProgramPlanLookupGuard {
    fn drop(&mut self) {
        PROGRAM_PLAN_LOOKUP.with(|cell| cell.set(self.prev));
    }
}

pub(super) fn planned_scalable(
    plans: &[WeightPlan],
    scope: WeightScope,
    kind: WeightKind,
) -> Result<ScalableWeight, PlanError> {
    let role = WeightRole { scope, kind };
    let missing = || PlanError::InvalidDefinition(format!("load plan is missing {scope:?}/{kind:?}"));
    if plans.is_empty() {
        return Err(missing());
    }
    let ptr = plans.as_ptr();
    let len = plans.len();
    let indexed = PROGRAM_PLAN_LOOKUP.with(|cell| {
        let ctx = cell.get()?;
        // SAFETY: `ProgramPlanLookupGuard` is stack-scoped inside `ModelLoadPlan::program_plan`,
        // where `load` is borrowed immutably for the entire call.
        let load = unsafe { &*ctx.load };
        let to_scalable = |plan: &WeightPlan| ScalableWeight {
            element: plan.resident,
            scale: plan.scale_extent(),
            scale_rows: plan.scale_rows(),
        };
        if ptr == ctx.target_ptr && len == ctx.target_len {
            match load.role_index.get(&role) {
                Some(&WeightSlot::Target(i)) => return Some(Ok(to_scalable(&load.target[i]))),
                None => {
                    if let Some(plan) = load
                        .unplaced_output
                        .iter()
                        .find(|w| w.role == role && head_component_scope(w.role.scope) == Ok(false))
                    {
                        return Some(Ok(to_scalable(plan)));
                    }
                    return Some(Err(missing()));
                }
                Some(_) => return None,
            }
        }
        if ctx.head_len > 0 && ptr == ctx.head_ptr && len == ctx.head_len {
            match load.role_index.get(&role) {
                Some(&WeightSlot::Head(i)) => {
                    if let Some(head) = load.head() {
                        return Some(Ok(to_scalable(&head[i])));
                    }
                }
                None => {
                    if let Some(plan) = load
                        .unplaced_output
                        .iter()
                        .find(|w| w.role == role && head_component_scope(w.role.scope) == Ok(true))
                    {
                        return Some(Ok(to_scalable(plan)));
                    }
                    return Some(Err(missing()));
                }
                Some(_) => return None,
            }
        }
        if ctx.vision_len > 0 && ptr == ctx.vision_ptr && len == ctx.vision_len {
            match load.role_index.get(&role) {
                Some(&WeightSlot::Vision(i)) => {
                    if let Some(vision) = load.vision.as_deref() {
                        return Some(Ok(to_scalable(&vision[i])));
                    }
                }
                None => return Some(Err(missing())),
                Some(_) => return None,
            }
        }
        None
    });
    if let Some(result) = indexed {
        return result;
    }
    plans
        .iter()
        .find(|plan| plan.role == role)
        .map(|plan| ScalableWeight {
            element: plan.resident,
            scale: plan.scale_extent(),
            scale_rows: plan.scale_rows(),
        })
        .ok_or_else(missing)
}

/// How the weights of one component become resident: the activation dtype
/// dense weights follow, and the layout packed weights are stored in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ResidentForm {
    activation: DType,
    layout: Layout,
}

/// The layout of a streamed table's slots where whole resident weights use
/// `layout`: `rows16`, one row to a tile, which every native backend's
/// row-gathering kernels read besides its resident layout, so that a slot
/// holds the one row a step names and no other.
pub fn streamed_layout(layout: Layout) -> Layout {
    match layout {
        Layout::Packet => Layout::Packet,
        Layout::Rows16 | Layout::Rows8 | Layout::Mma16 | Layout::Rows32 => Layout::Rows16,
    }
}

/// The layout resident packed weights use for an execution path on a device
/// backend (spec S1/E7): native kernels read the backend's own
/// (`BackendName::resident_layout`), every planned (compiled) kernel the
/// `packet` layout.
pub fn resident_layout(path: ExecutionPath, backend: BackendName) -> Layout {
    match path {
        ExecutionPath::Native => backend.resident_layout(),
        ExecutionPath::Planned => Layout::Packet,
    }
}

/// The external storage of an artifact encoding whose rows hold `width`
/// values (the stored last axis), with its own scales
/// ([`scaled_source_element`]).
pub fn source_element(encoding: Encoding, width: u64) -> Option<Element> {
    scaled_source_element(encoding, GgufScales::Own, width)
}

/// The external storage of an artifact encoding whose rows hold `width`
/// values, its scales where `scales` says: its dense element, or the
/// registry's source of such rows (`None` when the registry has none, and
/// of a dense encoding under a scale grid).
pub fn scaled_source_element(encoding: Encoding, scales: GgufScales, width: u64) -> Option<Element> {
    let dense = |dtype| (scales == GgufScales::Own).then(|| Element::dense(dtype));
    match encoding {
        Encoding::F32 => dense(DType::F32),
        Encoding::F16 => dense(DType::F16),
        Encoding::BF16 => dense(DType::BF16),
        _ => Element::gguf_source(encoding, scales, width),
    }
}

/// The resident storage of an artifact encoding with its own scales: that
/// of its source (`source_element`, of rows of `width` values) by
/// [`resident_storage`].
pub fn resident_element(
    encoding: Encoding,
    activations: ScaledActivations,
    width: u64,
    dense: DType,
    layout: Layout,
) -> Option<Element> {
    held_storage(
        encoding,
        GgufScales::Own,
        width,
        activations,
        dense,
        layout,
    )
}

/// The resident storage weight planning holds a stored weight of
/// `encoding` in, its scales where `scales` says, in rows of `width`
/// values: its source ([`scaled_source_element`]), then that source's
/// resident storage ([`resident_storage`]) for products taking
/// `activations` in `layout`. `None` when it has either none. The one
/// classification weight planning (`push_weight`) and model admission (the
/// engine's assessment) apply.
pub fn held_storage(
    encoding: Encoding,
    scales: GgufScales,
    width: u64,
    activations: ScaledActivations,
    dense: DType,
    layout: Layout,
) -> Option<Element> {
    resident_storage(scaled_source_element(encoding, scales, width)?, activations, dense, layout)
}

/// The tensors of a component (`tensors`) weight planning reads as weights,
/// each with where its scales are: under its grid of block scales where it
/// is read under one ([`ImportTransform::scale_grid`], the rule the binder
/// binds it by, `Tensors::companion_scale`, which also checks the grid),
/// of the codes its stored type names (`ScaleCodes::of_stored`, as the
/// binder reads them) over the tile its shape gives
/// (`ImportTransform::grid_tile`), else its own; `None` for a weight whose
/// grid is absent, of a type that names no codes, or tiles it by no tile,
/// whose scales are read nowhere.
/// A grid is read only with its weight, so it is not among them.
pub fn stored_weights(
    tensors: &[TensorDescriptor],
) -> impl Iterator<Item = (&TensorDescriptor, Option<GgufScales>)> {
    let grid = |tensor: &TensorDescriptor| ImportTransform::scale_grid(&tensor.name, tensor.encoding);
    let grids = tensors.iter().filter_map(grid).collect::<FxHashSet<_>>();
    let by_name = TensorIndex::new(tensors);
    tensors
        .iter()
        .filter(move |tensor| !grids.contains(&tensor.name))
        .map(move |tensor| {
            let scales = match grid(tensor) {
                Some(name) => by_name.get(&name).and_then(|stored| {
                    let codes = ScaleCodes::of_stored(stored.encoding)?;
                    let tile = ImportTransform::grid_tile(&tensor.shape, &stored.shape)?;
                    Some(GgufScales::Grid(crate::import_transforms::scale_grid(codes, tile)))
                }),
                None => Some(GgufScales::Own),
            };
            (tensor, scales)
        })
}

/// The packet storage holding the values alone of a matrix stored as
/// `source` (the activations a product takes do not change them): its
/// resident storage for rounded activations, decoding to F32, in the packet
/// layout, where a row's packets are consecutive bytes.
pub(crate) fn value_packets(source: Element) -> Option<Element> {
    resident_storage(
        source,
        ScaledActivations::Rounded,
        DType::F32,
        Layout::Packet,
    )
}

/// The activation operand recipe a resident weight takes for `kind`.
///
/// `draft_rows` (`draft.seismic`) requires `operands(CW) == 0` because its
/// fused join-and-GEMV path operates directly on activation rows without an
/// operand quantization stage, so `HeadCombine` keeps its packed weight format
/// (e.g. `mxfp8g32`) under rounded activations.
pub(crate) fn resident_activations(
    kind: WeightKind,
    descriptor: &WeightDescriptor,
) -> ScaledActivations {
    if matches!(kind, WeightKind::HeadCombine) {
        ScaledActivations::Rounded
    } else {
        crate::import_transforms::scaled_activations(descriptor)
    }
}

/// The one map from a stored source element to resident storage: dense
/// sources become `dense`; packed sources become what the registry's
/// conversion of the source writes in `layout` (from the device backend)
/// for the activations the weight's producer calibrated it for
/// (`ScaledActivations`). NVFP4's per-tensor F32 `.scale` is a separate
/// tensor; its W4A4 storage alone takes NVFP4 operands.
pub(crate) fn resident_storage(
    source: Element,
    activations: ScaledActivations,
    dense: DType,
    layout: Layout,
) -> Option<Element> {
    if source.dtype().is_some() {
        return (activations == ScaledActivations::Rounded).then_some(Element::dense(dense));
    }
    let operands = match activations {
        ScaledActivations::Rounded => OperandRecipe::Rounded,
        ScaledActivations::Nvfp4 => OperandRecipe::Nvfp4Rows,
        ScaledActivations::Nvfp4FourOverSixMae => OperandRecipe::Nvfp4FourOverSixMae,
        ScaledActivations::Mxfp8 => OperandRecipe::Mxfp8Rows,
    };
    source.converted(layout, operands)
}

/// Every element a weight can be resident as in `layout`: the image of
/// [`resident_storage`] over every encoding with its scales its own or a
/// grid's, activations and dense dtype, and both IQ4_NL sources (rows whose
/// width is a multiple of 256, and rows whose width is not), each once, in
/// a fixed order (the encodings with their own scales first).
pub fn resident_elements(layout: Layout) -> Vec<Element> {
    let mut elements = Vec::new();
    for scales in GgufScales::ALL {
        for dense in [DType::BF16, DType::F16, DType::F32] {
            for encoding in Encoding::ALL {
                for activations in [
                    ScaledActivations::Rounded,
                    ScaledActivations::Nvfp4,
                    ScaledActivations::Nvfp4FourOverSixMae,
                    ScaledActivations::Mxfp8,
                ] {
                    for width in [256, 32] {
                        let resident = held_storage(
                            encoding,
                            scales,
                            width,
                            activations,
                            dense,
                            layout,
                        );
                        match resident {
                            Some(element) if !elements.contains(&element) => elements.push(element),
                            _ => {}
                        }
                    }
                }
            }
        }
    }
    elements
}

pub(super) fn representation_bytes(element: Element, shape: &[u64]) -> Result<u64, String> {
    element
        .canonical_byte_len(shape)
        .map_err(|error| format!("{} shape {shape:?}: {error}", element.name()))
}

#[cfg(test)]
mod host_peak_tests {
    use super::*;

    /// The staged weight and the bound graph instances are never held
    /// together (graphs are bound after the import), so the peak takes the
    /// larger with the tables and the sealed plans, not their sum.
    #[test]
    fn the_planned_host_peak_is_its_terms_as_the_load_holds_them() {
        let peak = |staging, bound_graphs| HostPeak {
            tables: 100,
            staging,
            sealed_graphs: 500,
            bound_graphs,
        };
        assert_eq!(peak(300, 200).bytes().unwrap(), 100 + 500 + 300);
        assert_eq!(peak(0, 200).bytes().unwrap(), 100 + 500 + 200);
        // The tables are the system's cache of the artifact, not the
        // process's memory.
        assert_eq!(peak(300, 200).process_bytes().unwrap(), 500 + 300);
        assert!(
            HostPeak {
                tables: u64::MAX,
                ..peak(1, 1)
            }
            .bytes()
            .is_err()
        );
    }
}

#[cfg(test)]
mod vision_residency_tests {
    use super::*;
    use magnitude_family_contracts::{LinearPart, VisionLinearSite, VisionWeight};

    /// The resident element `push_weight` plans for a BF16 projector vector
    /// of `weight`.
    fn resident(weight: VisionWeight) -> Element {
        let inventory = [TensorDescriptor {
            name: "v.blk.0.vector".into(),
            shape: vec![64],
            encoding: Encoding::BF16,
            offset: 0,
            nbytes: 128,
        }];
        let mut out = Vec::new();
        let index = TensorIndex::new(&inventory);
        push_weight(
            &mut out,
            &index,
            ArtifactComponent {
                kind: ArtifactComponentKind::Projector,
                identity: ArtifactIdentity([0; 32]),
            },
            WeightScope::VisionBlock(0),
            WeightKind::Vision(weight),
            &WeightDescriptor::stored("v.blk.0.vector", [64]),
            ResidentForm {
                activation: DType::BF16,
                layout: Layout::Packet,
            },
        )
        .unwrap();
        out.remove(0).resident
    }

    /// A projector role its kernel reads in F32 alone is resident in F32
    /// whatever its stored element; any other keeps its stored element.
    #[test]
    fn a_bf16_projector_weight_its_kernel_reads_in_f32_is_resident_in_f32() {
        let f32_roles = [
            VisionWeight::QueryNorm,
            VisionWeight::KeyNorm,
            VisionWeight::Linear {
                site: VisionLinearSite::Up,
                part: LinearPart::InputMinimum,
            },
            VisionWeight::Linear {
                site: VisionLinearSite::Up,
                part: LinearPart::OutputMaximum,
            },
        ];
        for weight in f32_roles {
            assert_eq!(resident(weight), Element::f32(), "{weight:?}");
        }
        let bias = VisionWeight::Linear {
            site: VisionLinearSite::Up,
            part: LinearPart::Bias,
        };
        assert_eq!(resident(bias), Element::dense(DType::BF16));
    }
}

#[cfg(test)]
mod representation_byte_tests {
    use super::*;

    #[test]
    fn packed_residency_charges_each_row_and_packet_alignment() {
        let q4 = Element::named("q4k").unwrap();
        // Two half-packet rows occupy two packets, even though their total
        // logical element count is only one full packet.
        assert_eq!(representation_bytes(q4, &[2, 128]).unwrap(), 288);

        let q8 = Element::named("q8g32s").unwrap();
        // The resident packet has aligned planes, unlike the 34-byte GGUF
        // source packet.
        assert_eq!(representation_bytes(q8, &[2, 32]).unwrap(), 72);

        let q6 = Element::named("q6k").unwrap();
        assert_eq!(representation_bytes(q6, &[1, 256]).unwrap(), 212);
        assert_eq!(representation_bytes(Element::f16(), &[2, 3]).unwrap(), 12);
    }

    #[test]
    fn row_layouts_pad_rows_to_sixteen_bytes_and_mma16_rows_to_tiles() {
        // Qwen3.5 K = 2560, q4k:
        // - Rows16: codes 1280 | scales 120 -> 128 | supers 40 -> 48 = 1456 B/row.
        // - Mma16:  codes 1280 | tile factors (12 + 4) * 10 = 160    = 1440 B/row,
        //           with 17 rows padded to two 16-row tiles (32 rows).
        let rows16 = Element::stored("q4k", Layout::Rows16).unwrap();
        assert_eq!(representation_bytes(rows16, &[3, 2560]).unwrap(), 3 * 1456);
        let mma16 = Element::stored("q4k", Layout::Mma16).unwrap();
        assert_eq!(representation_bytes(mma16, &[17, 2560]).unwrap(), 32 * 1440);
        // A q6k row of one group: codes 128 | 64 | scales 16 | supers 2 -> 16.
        let q6 = Element::stored("q6k", Layout::Rows16).unwrap();
        assert_eq!(representation_bytes(q6, &[1, 256]).unwrap(), 224);
    }

    /// The registry owns the encoding map: every GGUF source it converts
    /// from is an artifact encoding's, its scales its own or a grid's, and
    /// every encoding with a source is resident in every layout, a dense one
    /// in the activation dtype and a packed one as its conversion writes it,
    /// in W4A4's NVFP4-operand element only where the conversion has one
    /// (sharing its storage).
    #[test]
    fn the_registry_owns_the_encoding_map() {
        let sources = || {
            Encoding::ALL.into_iter().flat_map(|encoding| {
                GgufScales::ALL.into_iter().flat_map(move |scales| {
                    [256, 32].map(|width| scaled_source_element(encoding, scales, width))
                })
            })
        };
        let reached: HashSet<Element> = sources().flatten().collect();
        for source in Element::external_sources() {
            assert!(reached.contains(&source), "{} is no encoding's source", source.name());
        }
        for source in sources().flatten() {
            for layout in Layout::ALL {
                let resident =
                    |activations| resident_storage(source, activations, DType::BF16, layout);
                let rounded = resident(ScaledActivations::Rounded).unwrap();
                let w4a4 = resident(ScaledActivations::Nvfp4);
                if source.dtype().is_some() {
                    assert_eq!((rounded, w4a4), (Element::bf16(), None));
                    continue;
                }
                assert_eq!(rounded.layout(), layout);
                assert_eq!(rounded.operand_recipe(), OperandRecipe::Rounded);
                if let Some(w4a4) = w4a4 {
                    assert_eq!(w4a4.operand_recipe(), OperandRecipe::Nvfp4Rows);
                    assert_eq!(
                        (w4a4.representation(), w4a4.layout()),
                        (rounded.representation(), layout)
                    );
                }
            }
        }
    }

    /// IQ4_NL rows of every width (a 2560-wide projection, a 640-wide
    /// expert down, a 160-wide table) read single blocks into iq4g32s, whose
    /// bytes are the stored blocks'.
    #[test]
    fn iq4_nl_reads_iq4g32s_at_every_row_width() {
        for (width, source, representation) in [
            (2560, "gguf_iq4_nl", "iq4g32s"),
            (640, "gguf_iq4_nl", "iq4g32s"),
            (160, "gguf_iq4_nl", "iq4g32s"),
        ] {
            let stored = source_element(Encoding::Iq4Nl, width).unwrap();
            assert_eq!(stored.name(), source);
            // 18 bytes per 32 stored values, whatever the packet.
            assert_eq!(
                stored.canonical_byte_len(&[2, width]).unwrap(),
                2 * width / 32 * 18
            );
            for layout in Layout::ALL {
                let element = resident_element(
                    Encoding::Iq4Nl,
                    ScaledActivations::Rounded,
                    width,
                    DType::BF16,
                    layout,
                )
                .unwrap();
                assert_eq!(
                    (element.representation(), element.layout()),
                    (representation, layout)
                );
            }
        }
    }
}

#[cfg(test)]
mod stored_table_tests {
    use super::*;
    use magnitude_family_contracts::SublayerIndex;

    #[test]
    fn imported_table_shared_state_uses_upload_but_slots_and_record_table_use_device() {
        let definition = crate::planning::fixtures::fixture_definition();
        let manifest = crate::planning::fixtures::fixture_manifest(&definition);
        let limits = crate::ResourceLimits { max_launch_rows: 2, max_prefill_rows: 2, max_launch_slots: 2, max_selected_rows: 2,
            max_drafting_slots: 2, exported_logits_rows: 0, max_images_per_request: 1, max_image_cells: 0,
            lookahead: false, chain_capacity: std::num::NonZeroUsize::MIN, conversations: std::num::NonZeroUsize::MIN };
        let mut load = ModelLoadPlan::derive(&manifest, &definition,
            ComponentSelection { head: false, vision: false }, Layout::Rows16, crate::PlannedMethod::Plain, limits).unwrap();
        let rows = STREAMED_TABLE_ROWS * 2;
        let descriptor = WeightDescriptor::stored("gathered", [rows, 128]);
        let inventory = [TensorDescriptor { name: descriptor.name.clone(), shape: vec![rows, 128],
            encoding: Encoding::F16, offset: 0, nbytes: rows * 128 * 2 }];
        let component = load.target[0].component;
        load.target.clear();
        let index = TensorIndex::new(&inventory);
        push_gathered_table(&mut load.target, &index, component,
            WeightRole { scope: WeightScope::Target, kind: WeightKind::Embedding }, &descriptor,
            ResidentForm { activation: DType::F16, layout: Layout::Rows16 }, false, TableReads {
                flights: TableFlights { flights: limits.flights(), lanes: 1, fronts: false },
                selected_rows: selected_read_rows(&definition, super::super::PlannedMethod::Plain, limits).unwrap(),
            }, None).unwrap();
        load.rebuild_role_index();
        let load = load.with_record_ports(BackendName::Vulkan);
        let table = &load.target[0];
        assert!(table.lands_selected_rows());
        let [directory, staged, landed, notice] = table.streamed_bytes().unwrap();
        let demand = load.weight_demands().unwrap()[0];
        assert_eq!(demand.shared, directory + landed + notice);
        assert_eq!(demand.device, table.resident_bytes + staged
            + seismic::record_table_bytes(table.record_table_entries().unwrap()).unwrap());
        assert_eq!(demand.checked_bytes().unwrap(), table.storage_bytes().unwrap()
            + seismic::record_table_bytes(table.record_table_entries().unwrap()).unwrap());
    }

    #[test]
    fn lookup_disk_step_seconds_prices_unheld_stored_and_imported_tables() {
        let definition = crate::planning::fixtures::qwen4exp_fixture_definition();
        let manifest = crate::planning::fixtures::stored_table_manifest(&definition);
        let limits = crate::planning::fixtures::LIMITS;
        let mut load = ModelLoadPlan::derive(
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            Layout::Rows16,
            crate::PlannedMethod::Plain,
            limits,
        )
        .unwrap();
        let read = magnitude_cost_model::ReadLine::new(150e-6, 1.0 / 5e9).unwrap();

        // Fixture n-gram table fits entirely in slots -> 0 uncached SSD lookup time.
        assert_eq!(load.lookup_disk_step_seconds(&definition, read, 1), 0.0);

        // Simulate a large unheld n-gram `StoredTable` (10x more rows than held slots -> 90% unheld).
        let ngram_weight = load
            .target
            .iter_mut()
            .find(|w| w.role.kind == WeightKind::NGramTable)
            .expect("ngram fixture has NGramTable");
        let held = ngram_weight.table_slots();
        if let Holding::Streamed(streamed) = &mut ngram_weight.holding {
            streamed.table_rows = held * 10;
        }
        let one_row = load.lookup_disk_step_seconds(&definition, read, 1);
        let four_rows = load.lookup_disk_step_seconds(&definition, read, 4);
        assert!(one_row > read.latency_seconds(), "unheld StoredTable must pay SSD latency + page transfer: {one_row}");
        assert!(four_rows > one_row, "multi-row verify ({four_rows}) must transfer more uncached pages than 1-row ({one_row})");
        assert_eq!(load.lookup_disk_step_seconds(&definition, read, 0), 0.0);
    }

    fn ngram_role() -> WeightRole {
        WeightRole {
            scope: WeightScope::TargetSublayer(SublayerIndex {
                block: 0,
                sublayer: 2,
            }),
            kind: WeightKind::NGramTable,
        }
    }

    /// Flash Next's n-gram table (320,001,536 rows 160 wide) in each
    /// 32-value block encoding a preset stores it in (160 is not a multiple
    /// of 256): resident in its rows16 form on every native backend, in as
    /// many slots as the bytes of `NGRAM_TABLE_STORED_ROWS` rows as stored
    /// hold (gguf-quant-unification.md §2, Memory). Q5_0 is Q4_K_M's.
    #[test]
    fn an_ngram_table_is_resident_in_the_bytes_of_its_stored_rows() {
        const ROWS: u64 = 320_001_536;
        let component = ArtifactComponent {
            kind: ArtifactComponentKind::Target,
            identity: ArtifactIdentity([0; 32]),
        };
        // (encoding, stored block bytes, resident, resident row bytes, slots)
        for (encoding, block, resident, row, slots) in [
            (Encoding::Iq4Nl, 18, "iq4g32s", 96, 2_764_800),
            (Encoding::Q8_0, 34, "q8g32s", 176, 2_848_581),
            (Encoding::Q4_0, 18, "q4g32s", 96, 2_764_800),
            (Encoding::Q5_0, 22, "q5g32s", 128, 2_534_400),
            (Encoding::Q5_1, 24, "q5g32", 144, 2_457_600),
            (Encoding::Mxfp4, 17, "mxfp4g32", 96, 2_611_200),
        ] {
            let stored_row = 5 * block;
            let inventory = [TensorDescriptor {
                name: "ngram".into(),
                shape: vec![ROWS, 160],
                encoding,
                offset: 0,
                nbytes: ROWS * stored_row,
            }];
            let index = TensorIndex::new(&inventory);
            let descriptor = WeightDescriptor::stored("ngram", [ROWS, 160]);
            for backend in BackendName::ALL {
                let mut out = Vec::new();
                push_stored_table(
                    &mut out,
                    &index,
                    component,
                    ngram_role(),
                    &descriptor,
                    ResidentForm {
                        activation: DType::BF16,
                        layout: resident_layout(ExecutionPath::Native, backend),
                    },
                )
                .unwrap();
                let [table] = &out[..] else {
                    panic!("one plan per table")
                };
                assert_eq!(
                    table.resident,
                    Element::stored(resident, Layout::Rows16).unwrap()
                );
                assert_eq!(table.shape, vec![1, slots, 160], "{encoding:?}");
                assert_eq!(table.resident_bytes, slots * row, "{encoding:?}");
                let budget = NGRAM_TABLE_STORED_ROWS * stored_row;
                assert!(table.resident_bytes <= budget && budget < table.resident_bytes + row);
                assert_eq!(table.streamed().unwrap().fill, TableFill::Stored);
                assert_eq!(
                    representation_bytes(table.upload, &table.stored_shape()).unwrap(),
                    ROWS * stored_row,
                );
                assert_eq!(
                    super::super::ImportPlan::new(out.iter()).peak_bytes(),
                    0,
                );
            }
        }
    }

    /// A table without a host row conversion into its resident form (a
    /// dense one) is refused.
    #[test]
    fn an_ngram_table_without_a_host_row_conversion_is_refused() {
        let inventory = [TensorDescriptor {
            name: "ngram".into(),
            shape: vec![64, 160],
            encoding: Encoding::F16,
            offset: 0,
            nbytes: 64 * 160 * 2,
        }];
        let index = TensorIndex::new(&inventory);
        let error = push_stored_table(
            &mut Vec::new(),
            &index,
            ArtifactComponent {
                kind: ArtifactComponentKind::Target,
                identity: ArtifactIdentity([0; 32]),
            },
            ngram_role(),
            &WeightDescriptor::stored("ngram", [64, 160]),
            ResidentForm {
                activation: DType::BF16,
                layout: Layout::Rows16,
            },
        )
        .unwrap_err();
        assert!(error.contains("no row conversion"), "{error}");
    }

    /// V4.1's n-gram table (384,006,168 E4M3 rows 256 wide under a `[1, 32]`
    /// UE8M0 grid, slice B's) plans as a stored table of the planar 264-byte
    /// rows of `gguf_f8_e4m3_e8m0_1x32` (a row's 256 bytes of codes, then
    /// its 8 scales, each read from its own tensor) converted into
    /// mxfp8g32, in the bytes of `NGRAM_TABLE_STORED_ROWS` such rows. A
    /// grid that one row's scales do not tile alone, and a grid absent from
    /// the component, are refused, naming it.
    #[test]
    fn a_gridded_ngram_table_plans_its_rows_as_their_tensors_ranges() {
        use magnitude_family_contracts::ScaleCodes;
        const ROWS: u64 = 384_006_168;
        const WEIGHT: &str = "per_layer_token_embd.weight";
        const SCALE: &str = "per_layer_token_embd.scale";
        let tensor = |name: &str, columns, encoding| TensorDescriptor {
            name: name.into(),
            shape: vec![ROWS, columns],
            encoding,
            offset: 0,
            nbytes: ROWS * columns,
        };
        let inventory = [tensor(WEIGHT, 256, Encoding::F8E4M3), tensor(SCALE, 8, Encoding::I8)];
        let descriptor = |tile| WeightDescriptor {
            name: WEIGHT.into(),
            shape: vec![ROWS, 256],
            transforms: vec![ImportTransform::ScaleBlocks {
                tensor: SCALE.into(),
                tile,
                codes: ScaleCodes::Ue8m0,
                activations: ScaledActivations::Rounded,
            }],
        };
        let component = ArtifactComponent { kind: ArtifactComponentKind::Target, identity: ArtifactIdentity([0; 32]) };
        let plan = |inventory: &[TensorDescriptor], tile| {
            let mut out = Vec::new();
            let form = ResidentForm { activation: DType::BF16, layout: Layout::Rows16 };
            push_stored_table(&mut out, &TensorIndex::new(inventory), component, ngram_role(), &descriptor(tile), form).map(|()| out.remove(0))
        };
        let table = plan(&inventory, [1, 32]).unwrap();
        assert_eq!(table.upload, Element::named("gguf_f8_e4m3_e8m0_1x32").unwrap());
        assert_eq!(table.resident, Element::stored("mxfp8g32", Layout::Rows16).unwrap());
        assert_eq!(table.streamed().unwrap().fill, TableFill::Stored);
        let row = representation_bytes(table.upload, &[1, 256]).unwrap();
        assert_eq!(row, 264);
        assert_eq!(stored_row_ranges(&[(WEIGHT, ROWS * 256), (SCALE, ROWS * 8)], ROWS, row), Ok(vec![256, 8]));
        let slot = representation_bytes(table.resident, &[1, 256]).unwrap();
        let budget = NGRAM_TABLE_STORED_ROWS * row;
        assert_eq!(table.shape, vec![1, budget / slot, 256]);
        assert!(table.resident_bytes <= budget && budget < table.resident_bytes + slot);
        let error = plan(&inventory, [32, 32]).unwrap_err();
        assert!(error.contains(WEIGHT) && error.contains("scale grid of its rows"), "{error}");
        let error = plan(&inventory[..1], [1, 32]).unwrap_err();
        assert!(error.contains(SCALE), "{error}");
    }

    /// The qwen4exp fixture with its n-gram table stored as Q5_0 blocks (as
    /// a Q4_K_M preset stores Flash Next's) plans on every native backend,
    /// its n-gram input reading the table's resident rows16 slots.
    #[test]
    fn a_q5_0_ngram_table_plans() {
        let definition = crate::planning::fixtures::qwen4exp_fixture_definition();
        let mut manifest = crate::planning::fixtures::stored_table_manifest(&definition);
        let mut offset = 0;
        for tensor in &mut manifest.target.tensors {
            if tensor.encoding == Encoding::Iq4Nl {
                tensor.encoding = Encoding::Q5_0;
                tensor.nbytes = tensor.shape.iter().product::<u64>() / 32 * 22;
            }
            tensor.offset = offset;
            offset += tensor.nbytes;
        }
        manifest.target.files[0].size = offset;
        for backend in BackendName::ALL {
            let load = ModelLoadPlan::derive(
                &manifest,
                &definition,
                ComponentSelection {
                    head: false,
                    vision: false,
                },
                resident_layout(ExecutionPath::Native, backend),
                crate::PlannedMethod::Plain,
                crate::planning::fixtures::LIMITS,
            )
            .unwrap();
            let plan = load.program_plan(&definition, KvCodec::Dense).unwrap();
            let bindings = plan
                .target()
                .blocks()
                .iter()
                .filter_map(|block| block.ngram())
                .collect::<Vec<_>>();
            assert!(!bindings.is_empty());
            for binding in bindings {
                assert_eq!(
                    binding.table,
                    Element::stored("q5g32s", Layout::Rows16).unwrap()
                );
            }
        }
    }

    #[test]
    fn zero_dimension_tables_and_leading_bytes_are_rejected() {
        assert_eq!(leading_bytes(0, 0, 0), None);
        assert_eq!(leading_bytes(16, 0, 0), None);
        assert_eq!(leading_bytes(16, 4, 2), Some(8));

        assert!(stored_row_ranges(&[("w", 0)], 0, 0).is_err());
        assert!(stored_row_ranges(&[("w", 0)], 4, 0).is_err());

        let component = ArtifactComponent {
            kind: ArtifactComponentKind::Target,
            identity: ArtifactIdentity([0; 32]),
        };
        let form = ResidentForm {
            activation: DType::BF16,
            layout: Layout::Rows16,
        };
        for shape in [vec![0, 256], vec![4, 0]] {
            let inventory = [TensorDescriptor {
                name: "tbl".into(),
                shape: shape.clone(),
                encoding: Encoding::F16,
                offset: 0,
                nbytes: 0,
            }];
            let index = TensorIndex::new(&inventory);
            let descriptor = WeightDescriptor::stored("tbl", [shape[0], shape[1]]);
            assert!(
                host_table(&index, component, ngram_role(), &descriptor, form, 1).is_err(),
                "host_table must reject zero-dimension shape {shape:?}"
            );
            assert!(
                push_stored_table(&mut Vec::new(), &index, component, ngram_role(), &descriptor, form).is_err(),
                "push_stored_table must reject zero-dimension shape {shape:?}"
            );
        }
    }
}

#[cfg(test)]
mod scale_grid_tests {
    use super::*;
    use crate::residency::Stored;
    use magnitude_family_contracts::ScaleCodes;
    use seismic::GridScale;
    use magnitude_artifacts::gguf::{GgufArtifact, StoredHeader};

    /// The grid of `scale` scales per `tile`.
    fn grid(scale: GridScale, tile: [u64; 2]) -> GgufScales {
        GgufScales::Grid(Grid { scale, tile })
    }

    const WEIGHT: &str = "blk.0.attn_q_b.weight";
    const SCALE: &str = "blk.0.attn_q_b.scale";
    /// Two 32×32 tiles of rows, eight of columns: every row holds every
    /// E4M3 code once.
    const SHAPE: [u64; 2] = [64, 256];
    /// The tiles' UE8M0 scales: the smallest, 2^0, 2^127, NaN, and between.
    const SCALES: [u8; 16] = [0, 1, 2, 64, 100, 120, 126, 127, 128, 134, 140, 200, 250, 253, 254, 255];

    /// One F8_E4M3 weight of a test file: `<stem>.weight`, a `shape` tensor
    /// of code `at` (as a byte) at element `at`, under its `<stem>.scale`
    /// grid shaped `grid` of `codes`, stored as `scales`.
    #[derive(Clone, Copy)]
    struct Gridded<'a> {
        stem: &'a str,
        shape: &'a [u64],
        grid: &'a [u64],
        codes: ScaleCodes,
        scales: &'a [u8],
    }

    /// The UE8M0-gridded weight [`WEIGHT`]: an I8 32×32 grid of [`SCALES`]
    /// over [`SHAPE`].
    const UE8M0_WEIGHT: Gridded<'static> = Gridded {
        stem: "blk.0.attn_q_b",
        shape: &SHAPE,
        grid: &[SHAPE[0] / 32, SHAPE[1] / 32],
        codes: ScaleCodes::Ue8m0,
        scales: &SCALES,
    };

    /// A GGUF of `weights`, each with its grid, and no metadata (a grid's
    /// stored type names its codes); `name` tells concurrent tests' files
    /// apart.
    fn gguf(weights: &[Gridded], name: &str) -> std::path::PathBuf {
        let header = StoredHeader::new(
            3,
            Vec::new(),
            weights.iter().flat_map(|weight| {
                [
                    (format!("{}.weight", weight.stem), weight.shape.to_vec(), Encoding::F8E4M3),
                    (format!("{}.scale", weight.stem), weight.grid.to_vec(), weight.codes.stored()),
                ]
            }),
        )
        .unwrap();
        let mut bytes = header.encode().unwrap();
        let data = bytes.len();
        let payloads = weights.iter().flat_map(|weight| {
            let codes = (0..weight.shape.iter().product::<u64>()).map(|at| at as u8).collect::<Vec<_>>();
            [codes, weight.scales.to_vec()]
        });
        for (tensor, payload) in header.tensors.iter().zip(payloads) {
            bytes.resize(data + tensor.offset as usize, 0);
            bytes.extend_from_slice(&payload);
        }
        let path = std::env::temp_dir().join(format!(
            "magnitude-scale-grid-{name}-{}.gguf",
            std::process::id()
        ));
        std::fs::write(&path, &bytes).unwrap();
        path
    }

    /// The E4M3 value of `code` (S.EEEE.MMM, bias 7, NaN at S.1111.111,
    /// no infinities), decoded independently of the registry.
    fn e4m3(code: u8) -> f64 {
        let (exponent, mantissa) = ((code >> 3) & 15, code & 7);
        let magnitude = match (exponent, mantissa) {
            (15, 7) => f64::NAN,
            (0, _) => f64::from(mantissa) * 2f64.powi(-9),
            _ => (1.0 + f64::from(mantissa) / 8.0) * 2f64.powi(i32::from(exponent) - 7),
        };
        if code & 0x80 != 0 { -magnitude } else { magnitude }
    }

    /// The F32 values [`UE8M0_WEIGHT`] imports to: each code's value times
    /// 2^(scale − 127) of its tile, exact in F64 and F32 alike, NaN under a
    /// NaN code or the NaN scale (255).
    fn ue8m0_reference() -> Vec<f32> {
        let columns = SHAPE[1] as usize;
        let tiles = columns / 32;
        (0..(SHAPE[0] * SHAPE[1]) as usize)
            .map(|at| match SCALES[at / columns / 32 * tiles + at % columns / 32] {
                255 => f32::NAN,
                scale => (e4m3(at as u8) * 2f64.powi(i32::from(scale) - 127)) as f32,
            })
            .collect()
    }

    /// Whether `values` are `expected` bit for bit, NaN for NaN.
    fn assert_bits(name: &str, values: &[f32], expected: &[f32]) {
        assert_eq!(values.len(), expected.len(), "{name}");
        for (at, (value, expected)) in values.iter().zip(expected).enumerate() {
            assert!(
                value.to_bits() == expected.to_bits() || value.is_nan() && expected.is_nan(),
                "{name} value {at}: code {:#04x}: {value:e}, not {expected:e}",
                at as u8
            );
        }
    }

    fn plan(
        inventory: &[TensorDescriptor],
        descriptor: &WeightDescriptor,
        layout: Layout,
    ) -> Result<WeightPlan, String> {
        let mut out = Vec::new();
        let index = TensorIndex::new(inventory);
        push_weight(
            &mut out,
            &index,
            ArtifactComponent {
                kind: ArtifactComponentKind::Target,
                identity: ArtifactIdentity([0; 32]),
            },
            WeightScope::Target,
            WeightKind::Query,
            descriptor,
            ResidentForm {
                activation: DType::F16,
                layout,
            },
        )?;
        Ok(out.remove(0))
    }

    /// Binds `weight` (`<stem>.weight`) of the file at `path` and imports it
    /// in `layout` as its plan uploads it, with its values as the registry
    /// decodes the upload.
    fn import(path: &std::path::Path, layout: Layout, weight: &Gridded) -> Result<(WeightPlan, Vec<f32>), String> {
        let artifact = GgufArtifact::open(path).unwrap();
        let metadata = magnitude_family_common::Metadata::new(artifact.directory(), "arch");
        let descriptor = magnitude_family_common::Tensors::new(&metadata)
            .unwrap()
            .bind(&format!("{}.weight", weight.stem), weight.shape)
            .unwrap();
        let plan = plan(&artifact.directory().tensors, &descriptor, layout).unwrap();
        let stored = Stored::from_gguf(&artifact, &descriptor).unwrap();
        let codes = crate::programs::native_import::stored_source_bytes(&stored).unwrap();
        let blocks = crate::import_transforms::upload_bytes(&plan, &stored, codes)?;
        let values = crate::import_transforms::dequantize(plan.source, weight.shape, &blocks).unwrap();
        let values = values.chunks_exact(4).map(|value| f32::from_le_bytes(value.try_into().unwrap())).collect();
        Ok((plan, values))
    }

    /// The pair imports as mxfp8g32, and its values are exactly code ×
    /// 2^(scale − 127): E4M3 subnormals and −0 kept, NaN codes and the NaN
    /// scale (255) NaN, a product past F32's range infinite.
    #[test]
    fn an_f8_e4m3_weight_under_its_ue8m0_grid_imports_its_exact_values() {
        let path = gguf(&[UE8M0_WEIGHT], "ue8m0");
        let (plan, values) = import(&path, Layout::Rows8, &UE8M0_WEIGHT).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(plan.source, Element::named("gguf_f8_e4m3_e8m0_32x32").unwrap());
        assert_eq!(plan.upload, plan.source);
        assert_eq!(plan.resident, Element::stored("mxfp8g32", Layout::Rows8).unwrap());
        // The upload is planar as the file stores it: the codes, a byte a
        // value, then the grid, a byte a 32×32 tile.
        assert_eq!(plan.source_bytes, SHAPE[0] * SHAPE[1] + SHAPE[0] * SHAPE[1] / (32 * 32));
        assert_bits("ue8m0", &values, &ue8m0_reference());
    }

    /// [`WEIGHT`] under a UE8M0 grid of `tile`, and the inventory of it
    /// and its grid.
    fn gridded(tile: [u64; 2]) -> (WeightDescriptor, [TensorDescriptor; 2]) {
        let descriptor = WeightDescriptor {
            name: WEIGHT.into(),
            shape: SHAPE.to_vec(),
            transforms: vec![ImportTransform::ScaleBlocks {
                tensor: SCALE.into(),
                tile,
                codes: ScaleCodes::Ue8m0,
                activations: ScaledActivations::Rounded,
            }],
        };
        let weight = TensorDescriptor {
            name: WEIGHT.into(),
            shape: SHAPE.to_vec(),
            encoding: Encoding::F8E4M3,
            offset: 0,
            nbytes: SHAPE[0] * SHAPE[1],
        };
        let grid = [SHAPE[0] / tile[0], SHAPE[1] / tile[1]];
        let scale = TensorDescriptor {
            name: SCALE.into(),
            shape: grid.to_vec(),
            encoding: Encoding::I8,
            offset: 0,
            nbytes: grid[0] * grid[1],
        };
        (descriptor, [weight, scale])
    }

    /// A component's weights are read with their scales: an F8_E4M3 matrix
    /// under its `.scale` grid, which is read only with it, of E8M0 scales
    /// stored as I8 and F32 ones as F32, over the tile the shapes give (a
    /// registered one or not), and under none when its grid is absent,
    /// stored otherwise, or tiles it by no tile; an NVFP4 weight's F32
    /// `.scale` is a weight of its own, and so its weight's scales are its
    /// blocks'.
    #[test]
    fn stored_weights_read_a_grid_with_its_weight() {
        let tensor = |name: &str, shape: &[u64], encoding| TensorDescriptor {
            name: name.into(),
            shape: shape.to_vec(),
            encoding,
            offset: 0,
            nbytes: 0,
        };
        let tensors = [
            tensor(WEIGHT, &SHAPE, Encoding::F8E4M3),
            tensor(SCALE, &[2, 8], Encoding::I8),
            tensor("blk.0.ffn_up.weight", &SHAPE, Encoding::Nvfp4),
            tensor("blk.0.ffn_up.scale", &[1], Encoding::F32),
            tensor("blk.1.attn_q_b.weight", &[256, 256], Encoding::F8E4M3),
            tensor("blk.1.attn_q_b.scale", &[2, 2], Encoding::F32),
            tensor("blk.2.attn_q_b.weight", &SHAPE, Encoding::F8E4M3),
            tensor("blk.2.attn_q_b.scale", &[2, 8], Encoding::F16),
            tensor("blk.3.attn_q_b.weight", &SHAPE, Encoding::F8E4M3),
            tensor("blk.4.attn_q_b.weight", &SHAPE, Encoding::F8E4M3),
            tensor("blk.4.attn_q_b.scale", &[3, 8], Encoding::I8),
            tensor("blk.5.attn_q_b.weight", &SHAPE, Encoding::F8E4M3),
            tensor("blk.5.attn_q_b.scale", &[64, 4], Encoding::I8),
        ];
        let read = stored_weights(&tensors)
            .map(|(tensor, scales)| (tensor.name.as_str(), scales))
            .collect::<Vec<_>>();
        assert_eq!(
            read,
            [
                (WEIGHT, Some(grid(GridScale::E8m0, [32, 32]))),
                ("blk.0.ffn_up.weight", Some(GgufScales::Own)),
                ("blk.0.ffn_up.scale", Some(GgufScales::Own)),
                ("blk.1.attn_q_b.weight", Some(grid(GridScale::F32, [128, 128]))),
                ("blk.2.attn_q_b.weight", None),
                ("blk.3.attn_q_b.weight", None),
                ("blk.4.attn_q_b.weight", None),
                ("blk.5.attn_q_b.weight", Some(grid(GridScale::E8m0, [1, 64]))),
            ]
        );
    }

    /// A weight under a grid whose tile no source registers is refused when
    /// planned, naming the weight and its tile: UE8M0 scales per `[32, 16]`
    /// or `[1, 64]`, F32 ones per `[32, 64]` or `[1, 128]`.
    #[test]
    fn a_grid_of_an_unregistered_tile_is_refused_naming_the_weight_and_tile() {
        for (codes, tile) in [
            (ScaleCodes::Ue8m0, [32, 16]),
            (ScaleCodes::Ue8m0, [1, 64]),
            (ScaleCodes::F32, [32, 64]),
            (ScaleCodes::F32, [1, 128]),
        ] {
            let (mut descriptor, inventory) = gridded(tile);
            let ImportTransform::ScaleBlocks { codes: at, .. } = &mut descriptor.transforms[0] else {
                unreachable!("a gridded weight");
            };
            *at = codes;
            let error = plan(&inventory, &descriptor, Layout::Rows8).unwrap_err();
            assert!(
                error.contains(WEIGHT) && error.contains(&format!("{tile:?}")) && error.contains("no source is registered"),
                "{codes:?} {tile:?}: {error}"
            );
        }
    }

    /// A weight whose grid is absent from its component, or stores other
    /// bytes than the planar source's beside its codes, is refused, naming
    /// the grid.
    #[test]
    fn a_grid_absent_or_of_other_bytes_is_refused_naming_it() {
        let (descriptor, [weight, mut scale]) = gridded([32, 32]);
        let error = plan(std::slice::from_ref(&weight), &descriptor, Layout::Rows8).unwrap_err();
        assert!(error.contains(WEIGHT) && error.contains(SCALE) && error.contains("absent"), "{error}");
        scale.nbytes += 1;
        let error = plan(&[weight, scale], &descriptor, Layout::Rows8).unwrap_err();
        assert!(error.contains(WEIGHT) && error.contains(SCALE), "{error}");
    }

    /// The weight is planned resident, and measured, in every backend's
    /// layout.
    #[test]
    fn mxfp8_is_planned_and_measured_on_every_backend() {
        let (descriptor, inventory) = gridded([32, 32]);
        for backend in BackendName::ALL {
            let layout = backend.resident_layout();
            let resident = Element::stored("mxfp8g32", layout).unwrap();
            let planned = plan(&inventory, &descriptor, layout);
            assert_eq!(planned.unwrap().resident, resident, "{backend:?}");
            assert!(resident_elements(layout).contains(&resident), "{backend:?}");
        }
    }

    /// F32 tile scales of GLM's `weight_scale_inv` kind: amax / 448 values,
    /// 1, the least admitted (2^-117) and its negation, zero and −0, a
    /// value whose products overflow F32, and values whose products with
    /// most codes round.
    const F32_SCALES: [f32; 16] = [
        1.0,
        0.012_345_678,
        2.232_142_9e-3,
        6.103_515_6e-5,
        1.0 / (1u128 << 117) as f32,
        -1.0 / (1u128 << 117) as f32,
        0.0,
        -0.0,
        3.0e38,
        -3.5,
        0.1,
        1.000_000_1,
        7.0e-30,
        -0.333_333_34,
        1234.567,
        2.0e-4,
    ];

    /// The F32 values a `shape` tensor of codes `at` (as a byte) under the
    /// `[128, 128]`-tiled grid of `scales` imports to, as an F32 reference
    /// computes them: each code's value times its tile's scale, one
    /// correctly rounded F32 product (an E4M3 value has 4 significant bits
    /// and an F32 scale 24, so their product is exact in F64 and rounds once
    /// to F32), NaN under a NaN code.
    fn f32_reference(shape: &[u64], scales: &[f32]) -> Vec<f32> {
        let (rows, columns) = (shape[shape.len() - 2] as usize, shape[shape.len() - 1] as usize);
        let tiles = columns / 128;
        (0..shape.iter().product::<u64>() as usize)
            .map(|at| {
                let (matrix, row, column) = (at / (rows * columns), at / columns % rows, at % columns);
                let scale = scales[(matrix * rows / 128 + row / 128) * tiles + column / 128];
                (e4m3(at as u8) * f64::from(scale)) as f32
            })
            .collect()
    }

    fn f32_bytes(scales: &[f32]) -> Vec<u8> {
        scales.iter().flat_map(|scale| scale.to_le_bytes()).collect()
    }

    /// One file holds an F8_E4M3 matrix under an I8 grid of UE8M0 scales
    /// beside a matrix, and a stack of them, under F32 scales per 128×128
    /// tile (an FP8 checkpoint's `weight_scale_inv`). In every backend's
    /// layout each imports in its own grid's codes: the UE8M0 one as
    /// mxfp8g32, every value its reference's (`ue8m0_reference`), and the
    /// F32 ones from `gguf_f8_e4m3_f32_128x128` as fp8g128, uploaded planar
    /// as stored (each matrix's codes, then its grid of a 4-byte scale per
    /// 128×128 tile) and every value the F32 reference's
    /// (`f32_reference`), E4M3 subnormals, −0 and NaN codes, the least
    /// scale and products past F32's range included.
    #[test]
    fn one_file_imports_ue8m0_and_f32_grids_to_their_exact_values() {
        let scales = f32_bytes(&F32_SCALES);
        let f32_weights = [
            Gridded { stem: "blk.1.ffn_down", shape: &[512, 512], grid: &[4, 4], codes: ScaleCodes::F32, scales: &scales },
            Gridded {
                stem: "blk.1.ffn_down_exps",
                shape: &[4, 256, 256],
                grid: &[4, 2, 2],
                codes: ScaleCodes::F32,
                scales: &scales,
            },
        ];
        let path = gguf(&[UE8M0_WEIGHT, f32_weights[0], f32_weights[1]], "mixed");
        for backend in BackendName::ALL {
            let layout = backend.resident_layout();
            let (plan, values) = import(&path, layout, &UE8M0_WEIGHT).unwrap();
            assert_eq!(plan.resident, Element::stored("mxfp8g32", layout).unwrap(), "{backend:?}");
            assert_bits(&format!("ue8m0 on {backend:?}"), &values, &ue8m0_reference());
            for weight in &f32_weights {
                let (plan, values) = import(&path, layout, weight).unwrap();
                let source = Element::named("gguf_f8_e4m3_f32_128x128").unwrap();
                assert_eq!((plan.source, plan.upload), (source, source));
                assert_eq!(plan.resident, Element::stored("fp8g128", layout).unwrap(), "{backend:?}");
                assert!(resident_elements(layout).contains(&plan.resident), "{backend:?}");
                assert_eq!(plan.shape, weight.shape);
                let count = weight.shape.iter().product::<u64>();
                assert_eq!(plan.source_bytes, count + count / (128 * 128) * 4);
                let name = format!("{} on {backend:?}", weight.stem);
                assert_bits(&name, &values, &f32_reference(weight.shape, &F32_SCALES));
            }
        }
        std::fs::remove_file(&path).unwrap();
    }

    /// A non-finite F32 scale, and a nonzero one below 2^-117 (where a
    /// backend's folded `(s · 2^-9) · q` stops being the one product),
    /// fail the import naming the scale; 2^-117 itself and zero import
    /// (`one_file_imports_ue8m0_and_f32_grids_to_their_exact_values`).
    #[test]
    fn an_f32_grid_of_unreadable_scales_is_refused() {
        let least = 1.0 / (1u128 << 117) as f32;
        for (bad, reason) in [
            (f32::NAN, "not finite"),
            (f32::INFINITY, "not finite"),
            (f32::NEG_INFINITY, "not finite"),
            (least / 2.0, "below 2^-117"),
            (-f32::from_bits(least.to_bits() - 1), "below 2^-117"),
            (f32::from_bits(1), "below 2^-117"),
        ] {
            let mut scales = F32_SCALES;
            scales[5] = bad;
            let scales = f32_bytes(&scales);
            let weight =
                Gridded { stem: "blk.0.attn_q_b", shape: &[512, 512], grid: &[4, 4], codes: ScaleCodes::F32, scales: &scales };
            let path = gguf(&[weight], "f32-refused");
            let error = import(&path, Layout::Rows8, &weight).unwrap_err();
            std::fs::remove_file(&path).unwrap();
            assert!(error.contains("scale 5 of the grid") && error.contains(reason), "{bad:e}: {error}");
        }
    }

    /// GLM's KDA q, k and v projections, stored apart (F8_E4M3 under F32
    /// 128×128 grids, codes `at` as bytes, each part its own scales), import
    /// as one fp8g128 weight of their rows in order: every value the F32
    /// reference's of its own part. A part stored in another encoding, or of
    /// another row width, is refused at plan time, naming it.
    #[test]
    fn a_projection_stored_in_parts_imports_their_rows_in_order() {
        const PARTS: [(&str, &str, [u64; 2], [u64; 2]); 3] = [
            ("blk.0.attn_q.weight", "blk.0.attn_q.scale", [256, 256], [2, 2]),
            ("blk.0.attn_k.weight", "blk.0.attn_k.scale", [256, 256], [2, 2]),
            ("blk.0.attn_v.weight", "blk.0.attn_v.scale", [128, 256], [1, 2]),
        ];
        let scales = [&F32_SCALES[0..4], &F32_SCALES[4..8], &F32_SCALES[8..10]];
        let header = StoredHeader::new(
            3,
            Vec::new(),
            PARTS.iter().flat_map(|&(weight, scale, shape, grid)| {
                [
                    (weight.to_owned(), shape.to_vec(), Encoding::F8E4M3),
                    (scale.to_owned(), grid.to_vec(), Encoding::F32),
                ]
            }),
        )
        .unwrap();
        let mut bytes = header.encode().unwrap();
        let data = bytes.len();
        let payloads = PARTS.iter().zip(scales).flat_map(|(&(_, _, shape, _), scales)| {
            [
                (0..shape[0] * shape[1]).map(|at| at as u8).collect::<Vec<_>>(),
                f32_bytes(scales),
            ]
        });
        for (tensor, payload) in header.tensors.iter().zip(payloads) {
            bytes.resize(data + tensor.offset as usize, 0);
            bytes.extend_from_slice(&payload);
        }
        let path = std::env::temp_dir().join(format!("magnitude-row-parts-{}.gguf", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let artifact = GgufArtifact::open(&path).unwrap();
        let metadata = magnitude_family_common::Metadata::new(artifact.directory(), "arch");
        let mut tensors = magnitude_family_common::Tensors::new(&metadata).unwrap();
        let descriptor = tensors
            .bind_rows(
                (PARTS[0].0, &PARTS[0].2[..]),
                &[(PARTS[1].0, &PARTS[1].2[..]), (PARTS[2].0, &PARTS[2].2[..])],
                false,
            )
            .unwrap();
        tensors.finish().unwrap();
        let inventory = artifact.directory().tensors.clone();
        let planned = plan(&inventory, &descriptor, Layout::Rows8).unwrap();
        let source = Element::gguf_source(Encoding::F8E4M3, GgufScales::Grid(Grid::REGISTERED[2]), 128).unwrap();
        assert_eq!((planned.source, planned.upload, planned.shape.clone()), (source, source, vec![640, 256]));
        assert_eq!(Some(planned.source_bytes), source.canonical_byte_len(&[640, 256]).ok());
        let stored = Stored::from_gguf(&artifact, &descriptor).unwrap();
        let codes = crate::programs::native_import::stored_source_bytes(&stored).unwrap();
        let blocks = crate::import_transforms::upload_bytes(&planned, &stored, codes).unwrap();
        let values = crate::import_transforms::dequantize(planned.source, &planned.shape, &blocks).unwrap();
        std::fs::remove_file(&path).unwrap();
        let expected = PARTS
            .iter()
            .zip(scales)
            .flat_map(|(&(_, _, shape, _), scales)| f32_reference(&shape, scales));
        for (at, (value, expected)) in values.chunks_exact(4).zip(expected).enumerate() {
            let value = f32::from_le_bytes(value.try_into().unwrap());
            assert!(
                value.to_bits() == expected.to_bits() || value.is_nan() && expected.is_nan(),
                "value {at}: {value:e}, not {expected:e}"
            );
        }
        assert_eq!(values.len(), 640 * 256 * 4);
        // v stored as BF16, or 128 wide, is no part of the weight.
        let edited = |edit: &dyn Fn(&mut TensorDescriptor)| {
            let mut inventory = inventory.clone();
            edit(inventory.iter_mut().find(|tensor| tensor.name == PARTS[2].0).unwrap());
            plan(&inventory, &descriptor, Layout::Rows8).unwrap_err()
        };
        for error in [
            edited(&|v| {
                v.encoding = Encoding::BF16;
                v.nbytes = 128 * 256 * 2;
            }),
            edited(&|v| {
                v.shape = vec![128, 128];
                v.nbytes = 128 * 128;
            }),
        ] {
            assert!(error.contains(PARTS[2].0), "{error}");
        }
    }

    /// GLM's fused KDA q, k and v projections at their real extents (each
    /// `[4096, 4096]` F8_E4M3 under an F32 128×128 grid) plan as one planar
    /// `[12288, 4096]` source, and its import source is a tensor a device
    /// addresses: its codes and its grid as a matrix's, not a flat run of
    /// 50,331,648 values (which a load refused). The file is sparse; only
    /// its header and extents matter.
    #[test]
    fn a_fused_planar_projection_at_real_extents_has_an_addressable_import_source() {
        const PARTS: [(&str, &str); 3] = [
            ("blk.0.attn_q.weight", "blk.0.attn_q.scale"),
            ("blk.0.attn_k.weight", "blk.0.attn_k.scale"),
            ("blk.0.attn_v.weight", "blk.0.attn_v.scale"),
        ];
        let header = StoredHeader::new(
            3,
            Vec::new(),
            PARTS.iter().flat_map(|&(weight, scale)| {
                [
                    (weight.to_owned(), vec![4096, 4096], Encoding::F8E4M3),
                    (scale.to_owned(), vec![32, 32], Encoding::F32),
                ]
            }),
        )
        .unwrap();
        let mut bytes = header.encode().unwrap();
        let data = bytes.len() as u64;
        let end = header.tensors.iter().map(|tensor| tensor.offset + tensor.nbytes).max().unwrap();
        let path = std::env::temp_dir().join(format!("magnitude-real-extents-{}.gguf", std::process::id()));
        {
            use std::io::Write;
            let mut file = std::fs::File::create(&path).unwrap();
            file.write_all(&std::mem::take(&mut bytes)).unwrap();
            file.set_len(data + end).unwrap();
        }
        let artifact = GgufArtifact::open(&path).unwrap();
        let metadata = magnitude_family_common::Metadata::new(artifact.directory(), "arch");
        let mut tensors = magnitude_family_common::Tensors::new(&metadata).unwrap();
        let rows = [4096u64, 4096];
        let descriptor = tensors
            .bind_rows((PARTS[0].0, &rows[..]), &[(PARTS[1].0, &rows[..]), (PARTS[2].0, &rows[..])], false)
            .unwrap();
        tensors.finish().unwrap();
        let planned = plan(&artifact.directory().tensors, &descriptor, Layout::Rows8).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(planned.shape, vec![3 * 4096, 4096]);
        assert!(planned.source.is_planar());
        let canonical = planned.source.canonical_byte_len(&planned.shape).unwrap();
        assert_eq!(planned.source_bytes, canonical);
        assert_eq!(canonical, 3 * 4096 * 4096 + (3 * 32) * 32 * 4);
        let catalog = seismic::Devices::discover(&[]).unwrap();
        let device = crate::test_support::open_backend(&catalog, BackendName::Cpu).unwrap();
        // SAFETY: nothing reads the tensor.
        let upload = unsafe { crate::resources::import_upload(&planned, &seismic::Charges::tally(&device)) }.unwrap();
        assert_eq!((upload.extents(), upload.byte_len()), (&planned.shape[..], canonical));
    }

    /// GLM's KDA convolution planes, stored apart as BF16 `[1, 8192, 1, 4]`,
    /// import as one `[3·8192, 4]` weight whose bytes are q's, k's and v's
    /// as stored, in order.
    #[test]
    fn convolution_planes_stored_apart_import_as_their_bytes_in_order() {
        const PLANES: [&str; 3] =
            ["blk.0.ssm_conv1d_q.weight", "blk.0.ssm_conv1d_k.weight", "blk.0.ssm_conv1d_v.weight"];
        const STORED: [u64; 4] = [1, 8192, 1, 4];
        let header = StoredHeader::new(
            3,
            Vec::new(),
            PLANES.iter().map(|name| ((*name).to_owned(), STORED.to_vec(), Encoding::BF16)),
        )
        .unwrap();
        let plane = |index: usize| {
            (0..8192 * 4u32).flat_map(move |at| ((at * 3 + index as u32) as u16).to_le_bytes()).collect::<Vec<_>>()
        };
        let mut bytes = header.encode().unwrap();
        let data = bytes.len();
        for (index, tensor) in header.tensors.iter().enumerate() {
            bytes.resize(data + tensor.offset as usize, 0);
            bytes.extend(plane(index));
        }
        let path = std::env::temp_dir().join(format!("magnitude-conv-planes-{}.gguf", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let artifact = GgufArtifact::open(&path).unwrap();
        let metadata = magnitude_family_common::Metadata::new(artifact.directory(), "arch");
        // GGUF strips trailing GGML unit axes (`[4, 1, 8192, 1]` -> `[4, 1, 8192]`),
        // so the opened directory reports `[8192, 1, 4]`.
        const CANONICAL: [u64; 3] = [8192, 1, 4];
        let descriptor = magnitude_family_common::Tensors::new(&metadata)
            .unwrap()
            .bind_rows(
                (PLANES[0], &CANONICAL[..]),
                &[(PLANES[1], &CANONICAL[..]), (PLANES[2], &CANONICAL[..])],
                true,
            )
            .unwrap();
        let planned = plan(&artifact.directory().tensors, &descriptor, Layout::Rows8).unwrap();
        assert_eq!((planned.source, planned.shape.clone()), (Element::bf16(), vec![3 * 8192, 4]));
        let stored = Stored::from_gguf(&artifact, &descriptor).unwrap();
        let own = crate::programs::native_import::stored_source_bytes(&stored).unwrap();
        let uploaded = crate::import_transforms::upload_bytes(&planned, &stored, own).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(uploaded, (0..3).flat_map(plane).collect::<Vec<_>>());
    }

    /// GLM's per-head latent projections, stored as BF16 stacks `attn_k_b`
    /// `[64, 512, 256]` and `attn_v_b` `[64, 256, 512]`, import with their
    /// leading axes merged into rows as the matrices `[64·512, 256]` and
    /// `[64·256, 512]` whose bytes are the stored bytes in order: no copy,
    /// transposition or composition at load.
    #[test]
    fn per_head_stacks_import_as_their_stored_bytes() {
        const STACKS: [(&str, [u64; 3]); 2] =
            [("blk.0.attn_k_b.weight", [64, 512, 256]), ("blk.0.attn_v_b.weight", [64, 256, 512])];
        let header = StoredHeader::new(
            3,
            Vec::new(),
            STACKS.iter().map(|(name, shape)| ((*name).to_owned(), shape.to_vec(), Encoding::BF16)),
        )
        .unwrap();
        let stack = |index: usize| {
            (0..64 * 512 * 256u32)
                .flat_map(move |at| ((at.wrapping_mul(7) + index as u32) as u16).to_le_bytes())
                .collect::<Vec<_>>()
        };
        let mut bytes = header.encode().unwrap();
        let data = bytes.len();
        for (index, tensor) in header.tensors.iter().enumerate() {
            bytes.resize(data + tensor.offset as usize, 0);
            bytes.extend(stack(index));
        }
        let path = std::env::temp_dir().join(format!("magnitude-head-stacks-{}.gguf", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let artifact = GgufArtifact::open(&path).unwrap();
        let metadata = magnitude_family_common::Metadata::new(artifact.directory(), "arch");
        let mut tensors = magnitude_family_common::Tensors::new(&metadata).unwrap();
        for (index, (name, stored)) in STACKS.iter().enumerate() {
            let descriptor = tensors
                .bind_transformed(name, stored, vec![ImportTransform::MergeLeadingAxes])
                .unwrap();
            let planned = plan(&artifact.directory().tensors, &descriptor, Layout::Rows8).unwrap();
            assert_eq!(
                (planned.source, planned.shape.clone()),
                (Element::bf16(), vec![stored[0] * stored[1], stored[2]])
            );
            let stored = Stored::from_gguf(&artifact, &descriptor).unwrap();
            let own = crate::programs::native_import::stored_source_bytes(&stored).unwrap();
            let uploaded = crate::import_transforms::upload_bytes(&planned, &stored, own).unwrap();
            assert!(uploaded == stack(index), "{name}: the upload differs from the stored bytes");
        }
        std::fs::remove_file(&path).unwrap();
    }

    /// Fixed-f32 roles (2D matrices like `HyperConnectionFunction`, 1D vectors
    /// like `QueryNorm`, and fixed-f32 vision norms) stored in packed GGUF
    /// encodings dequantize on the host to F32 and upload/reside as F32 across
    /// every backend layout, while non-fixed packed vision weights still target
    /// the activation dtype.
    #[test]
    fn fixed_f32_weights_with_packed_encodings_dequantize_to_f32() {
        use crate::planning::ImportProgramSlot;
        use magnitude_family_contracts::VisionWeight;

        let cases: &[(&str, WeightKind, &[u64], Encoding, DType)] = &[
            (
                "blk.0.hc_fn.weight",
                WeightKind::HyperConnectionFunction,
                &[2, 256],
                Encoding::Q8_0,
                DType::F32,
            ),
            (
                "blk.0.hc_fn_q4k.weight",
                WeightKind::HyperConnectionFunction,
                &[2, 256],
                Encoding::Q4K,
                DType::F32,
            ),
            (
                "blk.0.hc_fn_iq2.weight",
                WeightKind::HyperConnectionFunction,
                &[2, 256],
                Encoding::Iq2Xxs,
                DType::F32,
            ),
            (
                "blk.0.attn_q_norm.weight",
                WeightKind::QueryNorm,
                &[32],
                Encoding::Q8_0,
                DType::F32,
            ),
            (
                "v.blk.0.attn_q_norm.weight",
                WeightKind::Vision(VisionWeight::QueryNorm),
                &[32],
                Encoding::Q8_0,
                DType::F32,
            ),
            (
                "v.position_embd.weight",
                WeightKind::Vision(VisionWeight::Position),
                &[2, 32],
                Encoding::Q8_0,
                DType::BF16,
            ),
        ];

        let inventory: Vec<TensorDescriptor> = cases
            .iter()
            .map(|(name, _, shape, encoding, _)| {
                let count: u64 = shape.iter().product();
                let nbytes = count / encoding.block_elements() * encoding.block_bytes();
                TensorDescriptor {
                    name: (*name).to_owned(),
                    shape: shape.to_vec(),
                    encoding: *encoding,
                    offset: 0,
                    nbytes,
                }
            })
            .collect();
        let index = TensorIndex::new(&inventory);

        for backend in BackendName::ALL {
            let layout = resident_layout(ExecutionPath::Native, backend);
            let form = ResidentForm {
                activation: DType::BF16,
                layout,
            };
            for &(name, kind, shape, encoding, expected_resident) in cases {
                let descriptor = WeightDescriptor {
                    name: name.to_owned(),
                    shape: shape.to_vec(),
                    transforms: Vec::new(),
                };
                let mut out = Vec::new();
                push_weight(
                    &mut out,
                    &index,
                    ArtifactComponent {
                        kind: ArtifactComponentKind::Target,
                        identity: ArtifactIdentity([0; 32]),
                    },
                    WeightScope::Target,
                    kind,
                    &descriptor,
                    form,
                )
                .unwrap_or_else(|error| {
                    panic!("{name} ({encoding:?}, {backend:?}): {error}")
                });
                let planned = out.remove(0);
                let count: u64 = shape.iter().product();
                assert_eq!(planned.upload, Element::f32(), "{name} ({backend:?})");
                assert_eq!(
                    planned.resident,
                    Element::dense(expected_resident),
                    "{name} ({backend:?})"
                );
                assert!(planned.host_prepared(), "{name} ({backend:?})");
                assert_eq!(planned.source_bytes, count * 4, "{name} ({backend:?})");
                assert_eq!(
                    planned.resident_bytes,
                    count * u64::from(expected_resident.bytes()),
                    "{name} ({backend:?})"
                );
                assert_eq!(
                    ImportProgramSlot::of(&planned),
                    ImportProgramSlot::Dense {
                        source: DType::F32,
                        resident: expected_resident,
                    },
                    "{name} ({backend:?})"
                );
            }
        }
    }

    /// Quantized `VisionWeight::Linear` matrices stay packed in each native
    /// backend's layout whenever `vision_linear` admits them and packing
    /// strictly reduces resident memory (saving >2x VRAM on quantized
    /// projectors such as `mmproj-Muse-Glimmer-1.5-30B-INT4`), omit unused
    /// packing bounds (`bound == 0`), and fall back cleanly to dense storage
    /// for CUDA's unaligned `K % 64 != 0` shapes or tiny matrices whose tile
    /// padding exceeds dense BF16 (e.g. `[8, 256]` Q8_0 on Metal `Rows32`).
    #[test]
    fn quantized_vision_linear_weights_stay_packed_on_native_backends() {
        use magnitude_family_contracts::{LinearPart, VisionLinearSite, VisionWeight};
        let cases: &[(&str, &[u64], Encoding)] = &[
            ("v.blk.0.attn_q.weight", &[128, 128], Encoding::Q4_1),
            ("v.blk.0.ffn_down.weight", &[128, 256], Encoding::Q8_0),
            ("v.blk.0.narrow.weight", &[64, 32], Encoding::Q8_0),
            ("v.blk.0.tiny.weight", &[8, 256], Encoding::Q8_0),
        ];
        let inventory: Vec<TensorDescriptor> = cases
            .iter()
            .map(|(name, shape, encoding)| {
                let count: u64 = shape.iter().product();
                let nbytes = count / encoding.block_elements() * encoding.block_bytes();
                TensorDescriptor {
                    name: (*name).to_owned(),
                    shape: shape.to_vec(),
                    encoding: *encoding,
                    offset: 0,
                    nbytes,
                }
            })
            .collect();
        let index = TensorIndex::new(&inventory);
        let linear_weight = WeightKind::Vision(VisionWeight::Linear {
            site: VisionLinearSite::Query,
            part: LinearPart::Weight,
        });

        for backend in BackendName::ALL {
            let layout = resident_layout(ExecutionPath::Native, backend);
            let form = ResidentForm {
                activation: DType::BF16,
                layout,
            };
            for &(name, shape, encoding) in cases {
                let descriptor = WeightDescriptor {
                    name: name.to_owned(),
                    shape: shape.to_vec(),
                    transforms: Vec::new(),
                };
                let mut out = Vec::new();
                push_weight(
                    &mut out,
                    &index,
                    ArtifactComponent {
                        kind: ArtifactComponentKind::Projector,
                        identity: ArtifactIdentity([0; 32]),
                    },
                    WeightScope::VisionBlock(0),
                    linear_weight,
                    &descriptor,
                    form,
                )
                .unwrap_or_else(|error| panic!("{name} ({encoding:?}, {backend:?}): {error}"));
                let planned = out.remove(0);
                let source = source_element(encoding, shape[1]).unwrap();
                let expected_resident =
                    resident_storage(source, ScaledActivations::Rounded, DType::BF16, layout)
                        .unwrap();
                let packed_bytes = representation_bytes(expected_resident, shape).unwrap();
                let dense_bytes = shape.iter().product::<u64>() * 2;
                let aligned = layout != Layout::Mma16
                    || (shape[1].is_multiple_of(64) && shape[0].is_multiple_of(2));
                let stays_packed = aligned && packed_bytes < dense_bytes;
                assert_eq!(planned.bound, 0, "{name} ({backend:?}) vision weights need no packing bound");
                if stays_packed {
                    assert_eq!(planned.upload, source, "{name} ({backend:?})");
                    assert_eq!(planned.resident, expected_resident, "{name} ({backend:?})");
                    assert_eq!(planned.resident_bytes, packed_bytes, "{name} ({backend:?})");
                    assert!(
                        planned.resident_bytes < dense_bytes,
                        "{name} ({backend:?}) packed bytes {} should be smaller than dense BF16 {}",
                        planned.resident_bytes,
                        dense_bytes
                    );
                } else {
                    assert_eq!(planned.upload, Element::f32(), "{name} ({backend:?})");
                    assert_eq!(
                        planned.resident,
                        Element::dense(DType::BF16),
                        "{name} ({backend:?})"
                    );
                }
            }
        }
    }

    /// Host dequantization of packed `Q8_0` fixed-f32 weights (both 2D
    /// `HyperConnectionFunction` and 1D `QueryNorm`) through `upload_bytes`
    /// yields the exact F32 values for every block.
    #[test]
    fn fixed_f32_q8_0_upload_bytes_dequantize_exact_f32_values() {
        // One Q8_0 block: F16 scale = 0.5 (0x3800) followed by 32 signed i8 codes.
        let q8_block = |scale_f16: u16, offset: i8| -> Vec<u8> {
            let mut block = Vec::with_capacity(34);
            block.extend_from_slice(&scale_f16.to_le_bytes());
            for i in 0..32i8 {
                block.push((i - 16 + offset) as u8);
            }
            block
        };
        let hc_bytes: Vec<u8> = [q8_block(0x3800, 0), q8_block(0x3c00, 1)].concat();
        let norm_bytes = q8_block(0x3c00, 0);

        let header = StoredHeader::new(
            3,
            Vec::new(),
            [
                ("blk.0.hc_fn.weight".to_owned(), vec![2, 32], Encoding::Q8_0),
                ("blk.0.attn_q_norm.weight".to_owned(), vec![32], Encoding::Q8_0),
            ],
        )
        .unwrap();
        let mut bytes = header.encode().unwrap();
        let data = bytes.len();
        for (tensor, payload) in header.tensors.iter().zip([&hc_bytes, &norm_bytes]) {
            bytes.resize(data + tensor.offset as usize, 0);
            bytes.extend_from_slice(payload);
        }
        let path = std::env::temp_dir().join(format!(
            "magnitude-fixed-f32-q8-{}.gguf",
            std::process::id()
        ));
        std::fs::write(&path, &bytes).unwrap();
        let artifact = GgufArtifact::open(&path).unwrap();
        let index = TensorIndex::new(&artifact.directory().tensors);

        for (name, kind, shape, expected) in [
            (
                "blk.0.hc_fn.weight",
                WeightKind::HyperConnectionFunction,
                vec![2, 32],
                (0..32)
                    .map(|i| 0.5f32 * (i - 16) as f32)
                    .chain((0..32).map(|i| 1.0f32 * (i - 15) as f32))
                    .collect::<Vec<_>>(),
            ),
            (
                "blk.0.attn_q_norm.weight",
                WeightKind::QueryNorm,
                vec![32],
                (0..32).map(|i| 1.0f32 * (i - 16) as f32).collect::<Vec<_>>(),
            ),
        ] {
            let descriptor = WeightDescriptor {
                name: name.to_owned(),
                shape,
                transforms: Vec::new(),
            };
            let mut out = Vec::new();
            push_weight(
                &mut out,
                &index,
                ArtifactComponent {
                    kind: ArtifactComponentKind::Target,
                    identity: ArtifactIdentity([0; 32]),
                },
                WeightScope::Target,
                kind,
                &descriptor,
                ResidentForm {
                    activation: DType::BF16,
                    layout: Layout::Rows8,
                },
            )
            .unwrap();
            let planned = out.remove(0);
            let stored = Stored::from_gguf(&artifact, &descriptor).unwrap();
            let raw = crate::programs::native_import::stored_source_bytes(&stored).unwrap();
            let uploaded = crate::import_transforms::upload_bytes(&planned, &stored, raw).unwrap();
            let decoded: Vec<f32> = uploaded
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
                .collect();
            assert_eq!(decoded, expected, "{name}");
        }
        std::fs::remove_file(&path).unwrap();
    }
}

#[cfg(test)]
mod draft_path_floor_tests {
    use super::*;
    use magnitude_family_contracts::SublayerIndex;

    /// Chained MTP drafting holds untied large-vocabulary embeddings whole on
    /// every layout so chained draft passes never incur mid-graph `landed_read`
    /// host round trips; Metal (`Layout::Rows32`) also holds untied embeddings
    /// whole on plain decode to avoid zero-overlap `landed_read` micro
    /// command-buffer cuts inside `Entry`, while discrete layouts (`Mma16`,
    /// `Rows16`) keep large untied embeddings streamed on plain decode.
    #[test]
    fn chained_mtp_holds_embedding_whole_while_plain_streams_it() {
        let mut definition = crate::planning::fixtures::with_mtp_head(
            crate::planning::fixtures::fixture_definition(),
        );
        let vocab = STREAMED_TABLE_ROWS * 2;
        let hidden = definition.decoder.hidden;
        definition.decoder.vocabulary = vocab;
        definition.decoder.entry.embedding.shape = vec![vocab, hidden];
        definition.decoder.exit.output.shape = vec![vocab, hidden];
        let manifest = crate::planning::fixtures::fixture_manifest(&definition);
        let selection = crate::ComponentSelection {
            head: true,
            vision: false,
        };
        let mtp = crate::PlannedMethod::Mtp {
            greedy_proposals: 7,
            sampled_proposals: 7,
            widths: crate::DraftWidths::Adaptive,
        };
        for layout in [Layout::Rows32, Layout::Mma16, Layout::Rows16] {
            let mtp_load = ModelLoadPlan::derive(
                &manifest,
                &definition,
                selection,
                layout,
                mtp,
                crate::planning::fixtures::LIMITS,
            )
            .unwrap();
            let mtp_embedding = mtp_load
                .weights()
                .find(|w| {
                    w.role
                        == WeightRole {
                            scope: WeightScope::Target,
                            kind: WeightKind::Embedding,
                        }
                })
                .expect("target embedding planned");
            assert_eq!(
                mtp_embedding.holding,
                Holding::Whole,
                "chained MTP must hold embedding whole on {layout:?}"
            );
            assert!(
                mtp_embedding.streamed().is_none(),
                "chained MTP embedding must not be streamed on {layout:?}"
            );

            // Narrow q2g64 DraftOutput shortlist must be planned on every backend layout.
            let draft_output = mtp_load
                .weights()
                .find(|w| {
                    w.role
                        == WeightRole {
                            scope: WeightScope::HeadBlock(0),
                            kind: WeightKind::DraftOutput,
                        }
                })
                .expect("DraftOutput shortlist planned");
            assert!(draft_output.descriptor.is_shortlist());
            assert_eq!(draft_output.resident.representation(), "q2g64");
            assert_eq!(draft_output.resident.layout(), layout);

            // Plain decode holds untied embeddings whole on Metal (`Rows32`)
            // to eliminate zero-overlap `landed_read` micro command-buffer cuts
            // inside `Entry`, while keeping large untied embeddings streamed on
            // discrete layouts (`Mma16`, `Rows16`) so tight-VRAM GPUs still fit.
            let plain_load = ModelLoadPlan::derive(
                &manifest,
                &definition,
                crate::ComponentSelection {
                    head: false,
                    vision: false,
                },
                layout,
                crate::PlannedMethod::Plain,
                crate::planning::fixtures::LIMITS,
            )
            .unwrap();
            let plain_embedding = plain_load
                .weights()
                .find(|w| {
                    w.role
                        == WeightRole {
                            scope: WeightScope::Target,
                            kind: WeightKind::Embedding,
                        }
                })
                .expect("plain target embedding planned");
            if layout == Layout::Rows32 {
                assert_eq!(
                    plain_embedding.holding,
                    Holding::Whole,
                    "Metal plain decode must hold embedding whole on {layout:?}"
                );
                assert!(
                    plain_embedding.streamed().is_none(),
                    "Metal plain decode embedding must not be streamed on {layout:?}"
                );
                assert!(
                    !plain_embedding.lands_selected_rows(),
                    "Metal plain decode embedding must not require landed_read on {layout:?}"
                );
                let plain_resident_bytes = plain_embedding.resident_bytes;
                assert!(
                    mtp_load.has_streamed_embedding_fallback(),
                    "chained MTP must retain a streamed embedding fallback for partial streamed banks and tight fits"
                );
                assert!(
                    plain_load.has_streamed_embedding_fallback(),
                    "Metal plain decode must retain a streamed embedding fallback for partial streamed banks"
                );
                let streamed_load = plain_load
                    .with_streamed_embedding()
                    .expect("Metal plain decode swaps back to streamed embedding");
                assert!(streamed_load.has_streamed_embedding());
                assert!(!streamed_load.has_streamed_embedding_fallback());
                let streamed_emb = streamed_load
                    .weights()
                    .find(|w| {
                        w.role
                            == WeightRole {
                                scope: WeightScope::Target,
                                kind: WeightKind::Embedding,
                            }
                    })
                    .expect("streamed target embedding");
                assert!(streamed_emb.resident_bytes < plain_resident_bytes);
                assert!(streamed_emb.lands_selected_rows());
            } else {
                assert!(
                    plain_embedding.streamed().is_some(),
                    "discrete plain decode keeps large untied embedding streamed on {layout:?}"
                );
                assert!(
                    plain_embedding.lands_selected_rows(),
                    "discrete plain decode streamed embedding lands selected rows on {layout:?}"
                );
            }
        }
    }

    #[test]
    fn chained_mtp_offers_streamed_embedding_fallback() {
        let mut definition = crate::planning::fixtures::with_mtp_head(
            crate::planning::fixtures::fixture_definition(),
        );
        let vocab = STREAMED_TABLE_ROWS * 2;
        let hidden = definition.decoder.hidden;
        definition.decoder.vocabulary = vocab;
        definition.decoder.entry.embedding.shape = vec![vocab, hidden];
        definition.decoder.exit.output.shape = vec![vocab, hidden];
        let manifest = crate::planning::fixtures::fixture_manifest(&definition);
        let mtp = crate::PlannedMethod::Mtp {
            greedy_proposals: 7,
            sampled_proposals: 7,
            widths: crate::DraftWidths::Adaptive,
        };
        for layout in [Layout::Rows32, Layout::Mma16, Layout::Rows16] {
            let mtp_load = ModelLoadPlan::derive(
                &manifest,
                &definition,
                crate::ComponentSelection { head: true, vision: false },
                layout,
                mtp,
                crate::planning::fixtures::LIMITS,
            )
            .unwrap();
            assert!(
                mtp_load.has_streamed_embedding_fallback(),
                "chained MTP must retain streamed embedding fallback on {layout:?}"
            );
            let streamed = mtp_load
                .with_streamed_embedding()
                .expect("chained MTP must swap to streamed embedding on tight memory / streamed banks");
            assert!(streamed.has_streamed_embedding());
        }
    }

    /// `narrow_head_routed_experts` requantizes oversized (`q8_0`) draft routed
    /// experts to `gguf_q4_0` across every backend layout and leaves already
    /// narrow (`q4_0`) experts untouched.
    #[test]
    fn narrow_head_routed_experts_narrows_wide_and_keeps_narrow_across_layouts() {
        let shape = vec![4u64, 64, 128];
        let q8 = source_element(Encoding::Q8_0, 128).unwrap();
        let q4 = crate::shortlist::q4_0_upload_element();
        for layout in [Layout::Rows32, Layout::Mma16, Layout::Rows16] {
            let form = ResidentForm {
                activation: DType::BF16,
                layout,
            };
            let q8_res = resident_storage(q8, ScaledActivations::Rounded, DType::BF16, layout).unwrap();
            let q4_res = resident_storage(q4, ScaledActivations::Rounded, DType::BF16, layout).unwrap();
            let make_plan = |kind, source, resident: Element| WeightPlan {
                role: WeightRole {
                    scope: WeightScope::HeadSublayer(SublayerIndex {
                        block: 0,
                        sublayer: 1,
                    }),
                    kind,
                },
                component: ArtifactComponent {
                    kind: ArtifactComponentKind::Target,
                    identity: ArtifactIdentity([0; 32]),
                },
                source,
                upload: source,
                resident,
                shape: shape.clone(),
                descriptor: WeightDescriptor {
                    name: format!("{kind:?}.weight"),
                    shape: shape.clone(),
                    transforms: Vec::new(),
                },
                source_bytes: representation_bytes(source, &shape).unwrap(),
                resident_bytes: representation_bytes(resident, &shape).unwrap(),
                scale: None,
                bound: packing_bound(resident, &shape),
                holding: Holding::Whole,
                slice: crate::mesh::AxisSlice::Full,
            };
            let bf16 = Element::bf16();
            let bf16_res =
                resident_storage(bf16, ScaledActivations::Rounded, DType::BF16, layout).unwrap();
            let mut plans = vec![
                make_plan(WeightKind::ExpertGate, q8, q8_res),
                make_plan(WeightKind::ExpertUp, q4, q4_res),
                make_plan(WeightKind::ExpertDown, q8, q8_res),
                make_plan(WeightKind::MarkovProjection, bf16, bf16_res),
            ];
            narrow_head_routed_experts(&mut plans, form, layout).unwrap();
            assert!(plans[0].descriptor.is_draft_q4_0());
            assert_eq!(plans[0].upload, q4);
            assert_eq!(plans[0].resident, q4_res);
            assert!(!plans[1].descriptor.is_draft_q4_0());
            assert_eq!(plans[1].upload, q4);
            assert!(plans[2].descriptor.is_draft_q4_0());
            assert_eq!(plans[2].upload, q4);
            assert_eq!(plans[2].resident, q4_res);
            assert!(plans[3].descriptor.is_draft_q4_0());
            assert_eq!(plans[3].upload, q4);
            assert_eq!(plans[3].resident, q4_res);
        }
    }

    /// `narrow_draft_dense_weights` requantizes dense BF16 draft projections to
    /// `gguf_q8_0` across every backend layout while leaving norms, `Output`,
    /// `ConvolutionBase`, and already-quantized weights untouched.
    #[test]
    fn narrow_draft_dense_weights_narrows_bf16_projections_and_skips_non_projections() {
        let shape = vec![64u64, 128];
        let bf16 = Element::bf16();
        let q8 = crate::shortlist::q8_0_upload_element();
        for layout in [Layout::Rows32, Layout::Mma16, Layout::Rows16] {
            let form = ResidentForm {
                activation: DType::BF16,
                layout,
            };
            let q8_res = resident_storage(q8, ScaledActivations::Rounded, DType::BF16, layout).unwrap();
            let make_plan = |scope, kind, source: Element, resident: Element, shape: Vec<u64>| WeightPlan {
                role: WeightRole { scope, kind },
                component: ArtifactComponent {
                    kind: ArtifactComponentKind::Draft,
                    identity: ArtifactIdentity([0; 32]),
                },
                source,
                upload: source,
                resident,
                shape: shape.clone(),
                descriptor: WeightDescriptor {
                    name: format!("{kind:?}.weight"),
                    shape: shape.clone(),
                    transforms: Vec::new(),
                },
                source_bytes: representation_bytes(source, &shape).unwrap(),
                resident_bytes: representation_bytes(resident, &shape).unwrap(),
                scale: None,
                bound: packing_bound(resident, &shape),
                holding: Holding::Whole,
                slice: crate::mesh::AxisSlice::Full,
            };
            let sub0 = WeightScope::DraftSublayer(SublayerIndex { block: 0, sublayer: 0 });
            let sub1 = WeightScope::DraftSublayer(SublayerIndex { block: 0, sublayer: 1 });
            let mut plans = vec![
                make_plan(sub0, WeightKind::Query, bf16, bf16, shape.clone()),
                make_plan(sub1, WeightKind::DenseDown, bf16, bf16, shape.clone()),
                make_plan(sub0, WeightKind::ConvolutionProjection, bf16, bf16, shape.clone()),
                make_plan(WeightScope::Draft, WeightKind::SelectorHidden, bf16, bf16, shape.clone()),
                make_plan(WeightScope::Draft, WeightKind::DraftFusion, bf16, bf16, shape.clone()),
                // Must NOT be narrowed:
                make_plan(sub0, WeightKind::InputNorm, Element::f32(), Element::f32(), vec![128]),
                make_plan(sub0, WeightKind::ConvolutionBase, bf16, bf16, vec![2, 4, 128]),
                make_plan(WeightScope::Draft, WeightKind::Output, bf16, bf16, shape.clone()),
                make_plan(sub1, WeightKind::DenseUp, q8, q8_res, shape.clone()),
            ];
            narrow_draft_dense_weights(&mut plans, form, layout).unwrap();
            for i in 0..5 {
                assert!(plans[i].descriptor.is_draft_q8_0(), "plan {i} narrowed on {layout:?}");
                assert_eq!(plans[i].upload, q8);
                assert_eq!(plans[i].resident, q8_res);
            }
            for i in 5..9 {
                assert!(!plans[i].descriptor.is_draft_q8_0(), "plan {i} kept untouched on {layout:?}");
            }
        }
    }

    /// Separate drafts sharing an unpadded target vocabulary (`unpadded_vocabulary < vocabulary`,
    /// e.g. Inkling 2 Mini `200058 < 201024`) plan a sliced `q2g64` `DraftOutput` shortlist with
    /// `[Rows(0..200058), Shortlist]` and retain its repack `ImportProgramSlot` for eviction/reimport.
    #[test]
    fn unpadded_vocabulary_separate_draft_plans_sliced_shortlist_and_retains_import_slot() {
        let (mut definition, mut manifest) =
            crate::planning::fixtures::separate_draft_fixture(false);
        let padded_vocab = 201_024u64;
        let active_vocab = 200_058u64;
        let hidden = definition.decoder.hidden;
        definition.decoder.vocabulary = padded_vocab;
        definition.decoder.exit.unpadded_vocabulary = Some(active_vocab);
        definition.decoder.entry.embedding.shape = vec![padded_vocab, hidden];
        definition.decoder.exit.output.shape = vec![padded_vocab, hidden];

        for tensor in &mut manifest.target.tensors {
            if tensor.name == definition.decoder.entry.embedding.name {
                tensor.shape = vec![padded_vocab, hidden];
                tensor.nbytes = padded_vocab * hidden * 2;
            } else if tensor.name == definition.decoder.exit.output.name {
                tensor.shape = vec![padded_vocab, hidden];
                tensor.nbytes = (padded_vocab * hidden / 32) * 34; // Q8_0
            }
        }

        let selection = crate::ComponentSelection {
            head: true,
            vision: false,
        };
        let dflash = crate::PlannedMethod::DFlash {
            proposals: 3,
            widths: crate::DraftWidths::Adaptive,
        };
        let q2_upload = crate::shortlist::upload_element();
        let expected_transforms = vec![
            ImportTransform::Rows(magnitude_family_contracts::RowRange {
                start: 0,
                rows: active_vocab,
            }),
            ImportTransform::Shortlist,
        ];

        for layout in [Layout::Rows32, Layout::Mma16, Layout::Rows16] {
            let load = ModelLoadPlan::derive(
                &manifest,
                &definition,
                selection,
                layout,
                dflash,
                crate::planning::fixtures::LIMITS,
            )
            .unwrap();

            let target_output = load
                .weights()
                .find(|w| {
                    w.role
                        == WeightRole {
                            scope: WeightScope::Target,
                            kind: WeightKind::Output,
                        }
                })
                .expect("Target::Output planned");
            assert_eq!(target_output.shape, vec![active_vocab, hidden]);
            assert_eq!(
                target_output.descriptor.transforms,
                vec![ImportTransform::Rows(magnitude_family_contracts::RowRange {
                    start: 0,
                    rows: active_vocab,
                })]
            );

            let draft_output = load
                .weights()
                .find(|w| {
                    w.role
                        == WeightRole {
                            scope: WeightScope::Draft,
                            kind: WeightKind::DraftOutput,
                        }
                })
                .expect("Draft::DraftOutput shortlist planned for unpadded vocabulary");
            assert!(draft_output.descriptor.is_shortlist());
            assert_eq!(draft_output.descriptor.transforms, expected_transforms);
            assert_eq!(draft_output.shape, vec![active_vocab, hidden]);
            assert_eq!(draft_output.descriptor.shape, vec![active_vocab, hidden]);
            assert_eq!(draft_output.upload, q2_upload);
            assert_eq!(draft_output.resident.representation(), "q2g64");
            assert_eq!(draft_output.resident.layout(), layout);
            assert_eq!(
                draft_output.source_bytes,
                representation_bytes(q2_upload, &[active_vocab, hidden]).unwrap(),
                "source_bytes must charge sliced rows only on {layout:?}"
            );
            assert_eq!(
                draft_output.resident_bytes,
                representation_bytes(draft_output.resident, &[active_vocab, hidden]).unwrap(),
                "resident_bytes must charge sliced rows only on {layout:?}"
            );
            assert_eq!(
                crate::ImportProgramSlot::required_for(draft_output),
                Some(crate::ImportProgramSlot::Repack {
                    source: q2_upload,
                    resident: draft_output.resident,
                }),
                "DraftOutput repack slot must be retained for eviction/reimport on {layout:?}"
            );
        }
    }

    #[test]
    fn streamed_table_staging_delta_matches_weight_staging_bytes_and_deduplicates_tied_tables() {
        let flights = TableFlights {
            flights: super::super::FlightDepth::SERIAL,
            lanes: 2,
            fronts: false,
        };
        let make_streamed = |name: &str, role: WeightRole| WeightPlan {
            component: ArtifactComponent {
                kind: ArtifactComponentKind::Target,
                identity: ArtifactIdentity([0; 32]),
            },
            role,
            descriptor: WeightDescriptor::stored(name, [65536, 2048]),
            shape: vec![4096, 2048],
            source: Element::f16(),
            upload: Element::f16(),
            resident: Element::f16(),
            source_bytes: 65536 * 2048 * 2,
            resident_bytes: 4096 * 2048 * 2,
            scale: None,
            bound: 0,
            slice: crate::mesh::AxisSlice::Full,
            holding: Holding::Streamed(StreamedRows {
                table_rows: 65536,
                staging_rows: 512,
                landing_rows: 16,
                directory: DirectoryForm::Dense,
                fill: TableFill::Imported(flights),
            }),
        };
        let table = make_streamed(
            "engram.weight",
            WeightRole {
                scope: WeightScope::Target,
                kind: WeightKind::Embedding,
            },
        );
        let tied = make_streamed(
            "engram.weight",
            WeightRole {
                scope: WeightScope::Target,
                kind: WeightKind::Output,
            },
        );
        let expected_delta = table.staging_bytes(8).unwrap() - table.staging_bytes(1).unwrap();
        assert!(expected_delta > 0, "streamed table must grow staging bytes with places");
        let load = ModelLoadPlan {
            target: vec![table, tied],
            head: None,
            vision: None,
            host_tables: Vec::new(),
            readout_candidates: Vec::new(),
            readout_choices: Vec::new(),
            unplaced_output: Vec::new(),
            streamed_embedding: None,
            bank: None,
            record_ports: None,
            recorded_routes: false,
            decode_rows: magnitude_kernels::constants::VERIFY_ROWS,
            head_steps: 1,
            prefill_submission: crate::programs::graph::PrefillSubmission::Graphed,
            parks_drafter_for_prefill: false,
            target_readout_vocabulary: None,
            draft_input_basis: None,
            role_index: FxHashMap::default(),
            bank_table_index: FxHashMap::default(),
        };
        assert_eq!(load.streamed_table_staging_delta(1).unwrap(), 0);
        assert_eq!(
            load.streamed_table_staging_delta(8).unwrap(),
            expected_delta,
            "tied streamed tables must be counted once and match WeightPlan::staging_bytes delta"
        );
    }

    /// Regression for #879: optional component weight demands (`head_weight_demand`
    /// and `vision_weight_demand`) must preserve the exact `device` vs `shared`
    /// split for streamed `DeviceTable` weights (such as Nemotron-3.5-Lightning's
    /// DFlash own `token_embd.weight` `[131072, 2688]` BF16, whose host-shared
    /// directory 524,288 B + landing staging 172,032 B + notice 256 B = 696,576 B)
    /// rather than collapsing into a device-only byte total.
    #[test]
    fn head_and_vision_weight_demands_preserve_shared_device_table_split() {
        let flights = TableFlights {
            flights: super::super::FlightDepth::SERIAL,
            lanes: 2,
            fronts: false,
        };
        let make_streamed = |kind: ArtifactComponentKind, name: &str, role: WeightRole| WeightPlan {
            component: ArtifactComponent {
                kind,
                identity: ArtifactIdentity([match kind {
                    ArtifactComponentKind::Target => 0,
                    ArtifactComponentKind::Draft => 1,
                    ArtifactComponentKind::Projector => 2,
                }; 32]),
            },
            role,
            descriptor: WeightDescriptor::stored(name, [131_072, 2688]),
            shape: vec![16_416, 2688],
            source: Element::bf16(),
            upload: Element::bf16(),
            resident: Element::bf16(),
            source_bytes: 16_384 * 2688 * 2,
            resident_bytes: 16_416 * 2688 * 2,
            scale: None,
            bound: 0,
            slice: crate::mesh::AxisSlice::Full,
            holding: Holding::Streamed(StreamedRows {
                table_rows: 131_072,
                staging_rows: 512,
                landing_rows: 32,
                directory: DirectoryForm::Dense,
                fill: TableFill::Imported(flights),
            }),
        };
        let head_embd = make_streamed(
            ArtifactComponentKind::Draft,
            "token_embd.weight",
            WeightRole {
                scope: WeightScope::Draft,
                kind: WeightKind::Embedding,
            },
        );
        let vision_table = make_streamed(
            ArtifactComponentKind::Projector,
            "vision_embd.weight",
            WeightRole {
                scope: WeightScope::Vision,
                kind: WeightKind::Embedding,
            },
        );
        let load = ModelLoadPlan {
            target: Vec::new(),
            head: Some(HeadWeightsPlan {
                weights: vec![head_embd],
                own_history: false,
                residual_conditioning: None,
            }),
            vision: Some(vec![vision_table]),
            host_tables: Vec::new(),
            readout_candidates: Vec::new(),
            readout_choices: Vec::new(),
            unplaced_output: Vec::new(),
            streamed_embedding: None,
            bank: None,
            record_ports: Some(BackendName::Cuda),
            recorded_routes: false,
            decode_rows: magnitude_kernels::constants::VERIFY_ROWS,
            head_steps: 1,
            prefill_submission: crate::programs::graph::PrefillSubmission::Graphed,
            parks_drafter_for_prefill: false,
            target_readout_vocabulary: None,
            draft_input_basis: None,
            role_index: FxHashMap::default(),
            bank_table_index: FxHashMap::default(),
        };

        // Nemotron-3.5-Lightning DFlash shared DeviceTable breakdown:
        // directory (131_072 * 4 = 524_288) + landing (32 * 2688 * 2 = 172_032) + notice (32 * 2 * 4 = 256).
        const EXPECTED_SHARED: u64 = 524_288 + 172_032 + 256;
        assert_eq!(EXPECTED_SHARED, 696_576);

        let [_, head_total, vision_total] = weight_bytes_by_component(&load).unwrap();
        let head_demand = load.head_weight_demand().unwrap();
        let vision_demand = load.vision_weight_demand().unwrap();

        assert_eq!(head_demand.shared, EXPECTED_SHARED);
        assert!(head_demand.device > 0);
        assert_eq!(head_demand.device + head_demand.shared, head_total);
        assert_eq!(head_demand.host, 0);
        assert_eq!(head_demand.upload, 0);

        assert_eq!(vision_demand.shared, EXPECTED_SHARED);
        assert!(vision_demand.device > 0);
        assert_eq!(vision_demand.device + vision_demand.shared, vision_total);
    }
}


