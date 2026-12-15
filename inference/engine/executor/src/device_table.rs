//! Gathered tables on the device.
//!
//! A gathered table is a weight a kernel reads by row index. The device holds
//! it whole, or streamed (`DeviceTable`): slots for some of its rows and a
//! directory of every row's slot, with rows reaching their slots from the
//! artifact as steps name them. Which of the two is the weight plan's
//! (`WeightPlan::streamed`); a reader holds a `ResidentTable` and reads
//! either the same way.
//!
//! Nothing here knows which table it holds or what its readers compute.

use crate::planning::{DirectoryForm, TableFlights};
use crate::slot_directory::HostDirectory;
use crate::stored_table::StoredTable;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};

/// Whole and imported tables bind physical row indices. Stored tables
/// publish their row directory to the device.
#[derive(Clone)]
pub enum ResidentTable {
    /// A table the device holds whole: a row is its own index.
    Whole,
    Streamed(Arc<DeviceTable>),
    Stored(Arc<StoredTable>),
}

impl ResidentTable {
    /// A table the device holds whole: a row is its own index.
    pub fn whole() -> Self {
        Self::Whole
    }

    pub fn streamed(table: Arc<DeviceTable>) -> Self {
        Self::Streamed(table)
    }

    /// The stored table this is.
    pub fn stored(&self) -> Option<&Arc<StoredTable>> {
        match self {
            Self::Stored(table) => Some(table),
            _ => None,
        }
    }

    /// The streamed table this is.
    pub fn device(&self) -> Option<&Arc<DeviceTable>> {
        match self {
            Self::Streamed(table) => Some(table),
            _ => None,
        }
    }

    /// Device-visible storage beside slots and the staging ring.
    pub fn held_bytes(&self) -> u64 {
        match self {
            Self::Whole | Self::Streamed(_) => 0,
            Self::Stored(table) => table.directory_bytes(),
        }
    }

    /// The stagings a streamed table holds now, for the class of places it
    /// serves (`DeviceTable::hold_places`).
    pub fn staging_bytes(&self) -> u64 {
        match self {
            Self::Streamed(table) => table
                .staging
                .lock()
                .expect("device table staging lock is never poisoned")
                .values()
                .map(|slot| slot.tensor.storage_bytes())
                .sum(),
            Self::Whole | Self::Stored(_) => 0,
        }
    }

    /// The indices a kernel gathers `rows` by: the rows themselves, or a
    /// streamed table's slots, which brings the rows the device lacks ahead
    /// of the work queued next. -1 names no row (`gathered_row`): it stays
    /// -1, which a reader reads as zeros, and brings nothing. A stored
    /// table's rows are read only through its directory.
    pub fn indices(&self, rows: &[i32]) -> Result<Vec<i32>, String> {
        let named = rows
            .iter()
            .filter(|row| **row != -1)
            .map(|row| u64::try_from(*row).map_err(|_| format!("{row} names no table row")))
            .collect::<Result<Vec<_>, _>>()?;
        let table = match self {
            Self::Whole => return Ok(rows.to_vec()),
            Self::Streamed(table) => table,
            Self::Stored(_) => {
                return Err("a stored table's rows are read through its directory".into());
            }
        };
        let mut slots = table.slots(&named)?.into_iter();
        Ok(rows
            .iter()
            .map(|row| match row {
                -1 => -1,
                _ => slots.next().expect("a slot for each named row"),
            })
            .collect())
    }
}

/// Tiles bound for adjacent slots: the first rows of the tiles, in the order
/// of their slots, and the tensor of those slots.
pub struct TileRun<'a> {
    pub tiles: &'a [u64],
    pub slots: seismic::Tensor,
}

/// Where a streamed table's tiles come from.
pub trait TileSource: Send + Sync {
    /// Queue the tiles of every run into their slots, together, through
    /// `staging`: the tiles' rows as the table stores them, run after run.
    /// Device work queued after it finds the tiles in their slots. The
    /// completion of the device work that reads `staging`, which the host
    /// writes again only once it has completed; none where nothing on the
    /// device reads it.
    fn bring(
        &self,
        runs: &[TileRun<'_>],
        staging: &mut seismic::Tensor,
    ) -> Result<Option<seismic::kernel::PendingDispatch>, String>;
}

/// Each call to `ResidentTable::indices` resolves the selected logical
/// rows once. A miss reserves a tile through the host clock and submits
/// its conversion before the gather on the same device queue. Only the
/// tensor of physical indices crosses the dispatch boundary.
pub struct DeviceTable {
    slots: seismic::Tensor,
    /// The stagings a host step's tiles pass through, as stored: one for
    /// each bring the table's lanes can have in flight at the class held
    /// (`TableFlights::stagings`), each written again only once the
    /// conversion that last read it has completed.
    staging: Mutex<seismic::FlightRing<StagingSlot, seismic::kernel::PendingDispatch>>,
    /// The rows one staging holds, as `stored`.
    staging_rows: u64,
    stored: seismic::Element,
    flights: TableFlights,
    source: Box<dyn TileSource>,
    kept: Option<KeptRows>,
    /// Whether the kept rows were written as the load settled.
    settled: crate::settle::Once,
    slot_tiles: usize,
    state: Mutex<State>,
}

struct State {
    tiles: HostDirectory,
    /// Per regular tile of slots, whether a step ever named its tile, here
    /// or when the table was last served: the tiles kept for the next time.
    served: Vec<bool>,
    /// Per regular tile of slots, the last host step that named its tile.
    named: Vec<u32>,
    /// The host steps queued so far.
    step: u32,
    /// The regular tiles of slots given a tile before the first step, the
    /// first ones.
    seeded: usize,
}

impl State {
    fn next_step(&mut self) {
        self.step = self.step.wrapping_add(1);
        if self.step == 0 {
            // The step count came round: no slot is named by a step yet.
            self.named.fill(0);
            self.step = 1;
        }
    }

    fn slot_tile(&self, first: u64) -> Option<usize> {
        self.tiles
            .slot(first)
            .map(|slot| (slot / self.tiles.tile_rows()) as usize)
    }
}

/// The rows steps named, kept in a file for the next time the table is
/// served. An optimization: a file that cannot be read or written keeps
/// none. The file is published whole without a lock ([`seismic_io::Store::publish`]):
/// every writer of one table's rows writes rows any reader may seed from,
/// and the last to land is kept. It states its count of rows and ends in a
/// newline, so a file a crash left torn reads as none, never as fewer rows.
///
/// The directory lies in the kernel cache (`table-rows`), whose eviction
/// places each file as an entry of its own; its writes are not counted
/// toward the cache's eviction trigger: a table's rows are kilobytes against
/// the quarter of its capacity the trigger waits for, and every opening of
/// the cache evicts.
pub struct KeptRows {
    store: seismic_io::Store,
    name: PathBuf,
}

impl KeptRows {
    /// The file in `directory` of the table `table` describes: everything
    /// its rows and their slots depend on.
    pub fn of(directory: &Path, table: &str) -> Result<Self, seismic_io::StoreError> {
        let name = Sha256::digest(table.as_bytes())
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        Ok(Self {
            store: seismic_io::Store::open(directory.to_owned(), seismic_io::Privacy::Shared)?,
            name: PathBuf::from(format!("{name}.rows")),
        })
    }

    /// Where the rows are kept.
    #[cfg(test)]
    fn path(&self) -> PathBuf {
        self.store.root().join(&self.name)
    }

    pub(crate) fn read(&self) -> Vec<u64> {
        self.store
            .read(&self.name, KEPT_ROWS_BYTES)
            .ok()
            .flatten()
            .and_then(|bytes| String::from_utf8(bytes).ok())
            .and_then(|text| {
                let mut fields = text.strip_suffix('\n')?.split(' ');
                let count = fields.next()?.parse::<usize>().ok()?;
                let rows = fields
                    .map(|row| row.parse().ok())
                    .collect::<Option<Vec<_>>>()?;
                (rows.len() == count).then_some(rows)
            })
            .unwrap_or_default()
    }

    pub(crate) fn write(&self, rows: &[u64]) {
        let text = std::iter::once(rows.len())
            .map(|count| count.to_string())
            .chain(rows.iter().map(u64::to_string))
            .collect::<Vec<_>>()
            .join(" ")
            + "\n";
        let _ = self.store.shared().and_then(|shared| {
            shared.publish(&self.name, seismic_io::Durability::Volatile, |file| {
                std::io::Write::write_all(file, text.as_bytes())
            })
        });
    }
}

/// The most bytes a table's kept rows are read as: a row's index is at most
/// twenty digits and a space, and no table keeps more than its slots.
const KEPT_ROWS_BYTES: u64 = 64 << 20;

impl Drop for DeviceTable {
    fn drop(&mut self) {
        crate::settle::Owed::settle(self);
    }
}

/// The rows its steps named are kept for the next load, once: as the load
/// settles, or else as the table drops.
impl crate::settle::Owed for DeviceTable {
    fn settle(&self) {
        if self.settled.first() {
            let state = self.state();
            self.keep(&state);
        }
    }
}

/// One staging tensor in [`DeviceTable`]'s flight ring, tagged with whether it
/// belongs to the permanent floor (`ArenaClaim`) or an elastic prompt-group
/// class (`GroupClass` / `CacheKind::GraphSlots`).
struct StagingSlot {
    tensor: seismic::Tensor,
    floor: bool,
}

/// Additional stagings allocated by [`DeviceTable::prepare_places`] and
/// installed infallibly by [`DeviceTable::install_places`].
pub struct PreparedStagings {
    target: usize,
    grown: Vec<StagingSlot>,
}

impl DeviceTable {
    /// The steps after which a table's rows are kept: a process that ends
    /// without dropping the table still leaves the rows its first steps
    /// named.
    const KEPT_AFTER_STEPS: u32 = 256;

    /// A table of `rows` rows, each of `element` and `row_shape` and stored
    /// as `stored`, in `slots` slots on `device`,
    /// with stagings for host steps that bring up to `staging_rows` rows, as
    /// many as `flights` has in flight at the floor's class of one place. Its
    /// slots are empty (`seed`).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        charges: &seismic::Charges,
        element: seismic::Element,
        stored: seismic::Element,
        rows: u64,
        row_shape: &[u64],
        slots: u64,
        staging_rows: u64,
        flights: TableFlights,
        form: DirectoryForm,
        source: Box<dyn TileSource>,
        kept: Option<KeptRows>,
    ) -> Result<Self, String> {
        let failed = |error: &dyn std::fmt::Display| format!("device table: {error}");
        let tile = element.tile_rows();
        if rows % tile != 0 || slots % tile != 0 || staging_rows % tile != 0 || slots == 0 {
            return Err(format!(
                "a table of {rows} rows in {slots} slots staged {staging_rows} rows at a time is not whole tiles of {tile} rows"
            ));
        }
        let shape = |rows: u64| {
            std::iter::once(rows)
                .chain(row_shape.iter().copied())
                .collect::<Vec<_>>()
        };
        let slot_tiles = (slots / tile) as usize;
        let slots_tensor = seismic::Tensor::zeros(charges, element, &shape(slots))
            .map_err(|error| failed(&error))?;
        let table = Self {
            settled: Default::default(),
            staging: Mutex::default(),
            staging_rows,
            stored,
            flights,
            slots: slots_tensor,
            source,
            kept,
            slot_tiles,
            state: Mutex::new(State {
                tiles: HostDirectory::new(rows, slots, tile, form),
                served: vec![false; slot_tiles],
                named: vec![0; slot_tiles],
                step: 0,
                seeded: 0,
            }),
        };
        let prepared = table
            .prepare_places_with_floor(charges, 1, true)
            .map_err(|error| failed(&error))?;
        table.install_places(prepared);
        Ok(table)
    }

    /// Allocate the additional stagings a class of `places` places needs beyond
    /// those currently held, without mutating the ring yet.
    pub fn prepare_places(
        &self,
        charges: &seismic::Charges,
        places: usize,
    ) -> Result<PreparedStagings, seismic::TensorError> {
        self.prepare_places_with_floor(charges, places, false)
    }

    fn prepare_places_with_floor(
        &self,
        charges: &seismic::Charges,
        places: usize,
        floor: bool,
    ) -> Result<PreparedStagings, seismic::TensorError> {
        let target = self.flights.stagings(places);
        let need = target.saturating_sub(
            self.staging
                .lock()
                .expect("device table staging lock is never poisoned")
                .len(),
        );
        let mut grown = Vec::with_capacity(need);
        for _ in 0..need {
            let tensor = staging(charges, &self.slots, self.stored, self.staging_rows)?;
            grown.push(StagingSlot { tensor, floor });
        }
        Ok(PreparedStagings { target, grown })
    }

    /// Single floor-aware detach/retire owner for both downward `install_places`
    /// and `take_places`/`release_places`: detaches non-floor (`GroupClass`)
    /// stagings first so permanent floor stagings (`ArenaClaim`) are never
    /// dropped in their place even after ring rotation, returning completed
    /// detached tensors without dropping them so callers can free pinned host
    /// backing off the scheduler thread.
    fn shrink_places(&self, target: usize) -> Vec<seismic::Tensor> {
        self.staging
            .lock()
            .expect("device table staging lock is never poisoned")
            .shrink_take_where(target, |slot| !slot.floor)
            .into_iter()
            .map(|slot| slot.tensor)
            .collect()
    }

    /// Install stagings prepared by [`Self::prepare_places`]. Infallible.
    /// Downward installs shrink through [`Self::shrink_places`] so permanent
    /// floor stagings (`ArenaClaim`) are preserved ahead of class stagings
    /// (`GroupClass`) even after ring rotation.
    pub fn install_places(&self, prepared: PreparedStagings) {
        if prepared.target
            < self
                .staging
                .lock()
                .expect("device table staging lock is never poisoned")
                .len()
        {
            drop(self.shrink_places(prepared.target));
            return;
        }
        let mut ring = self
            .staging
            .lock()
            .expect("device table staging lock is never poisoned");
        let mut grown = prepared.grown.into_iter();
        ring.resize(
            prepared.target,
            || -> Result<StagingSlot, std::convert::Infallible> {
                Ok(grown.next().expect("prepared stagings cover target"))
            },
        )
        .expect("installing prepared stagings is infallible");
    }

    /// Hold the stagings a class of `places` places has in flight
    /// (`TableFlights::stagings`): grown for a larger class, the least
    /// recently used released for a smaller once their conversions complete.
    /// Atomic: a failed allocation leaves the ring untouched.
    pub fn hold_places(
        &self,
        charges: &seismic::Charges,
        places: usize,
    ) -> Result<(), seismic::TensorError> {
        let prepared = self.prepare_places(charges, places)?;
        self.install_places(prepared);
        Ok(())
    }

    /// Detach the non-floor stagings beyond the floor's without dropping them
    /// so the caller can free pinned host backing off the scheduler thread,
    /// preserving permanent floor stagings (`ArenaClaim`) even after rotation.
    pub fn take_places(&self) -> Vec<seismic::Tensor> {
        self.shrink_places(self.flights.stagings(1))
    }

    /// The floor's stagings alone held again, a class's released: releases
    /// non-floor (`GroupClass`) stagings first so permanent floor stagings
    /// (`ArenaClaim`) are never dropped in their place even after ring rotation.
    pub fn release_places(&self) {
        drop(self.take_places());
    }

    /// The bytes of the stagings a class of `places` places holds
    /// ([`Self::hold_places`]).
    pub fn staging_bytes(&self, places: usize) -> Result<u64, String> {
        let shape = std::iter::once(self.staging_rows)
            .chain(self.slots.extents()[1..].iter().copied())
            .collect::<Vec<_>>();
        let entry = self
            .stored
            .canonical_byte_len(&shape)
            .map_err(|error| format!("device table staging: {error}"))?;
        entry
            .checked_mul(self.flights.stagings(places) as u64)
            .ok_or_else(|| "device table staging bytes overflow".to_owned())
    }

    pub fn slots_tensor(&self) -> &seismic::Tensor {
        &self.slots
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().expect("device table lock")
    }

    fn tile_rows(&self) -> u64 {
        self.slots.element().tile_rows()
    }

    /// Fill the slots before the table's first step, the rows worth most
    /// first: the rows steps named when the table was last served, then the
    /// table's first rows. The clock reaches the last slots first, so the
    /// least valuable rows are the first replaced.
    pub fn seed(&self, charges: &seismic::Charges) -> Result<(), String> {
        let kept = self.kept.as_ref().map_or_else(Vec::new, KeptRows::read);
        self.hold(charges, kept, true)?;
        self.hold(charges, 0..self.slot_tiles as u64 * self.tile_rows(), false)
    }

    /// Bring the tiles of `rows` the device does not hold into the slots no
    /// tile was given yet, as many as those take, and wait for them: the
    /// table's first step finds the device idle. Rows outside the table name
    /// none. `served`: steps named these rows when the table was last
    /// served.
    fn hold(
        &self,
        charges: &seismic::Charges,
        rows: impl IntoIterator<Item = u64>,
        served: bool,
    ) -> Result<(), String> {
        let tile = self.tile_rows();
        let (absent, taken) = {
            let mut state = self.state();
            let mut absent = rows
                .into_iter()
                .filter(|row| state.tiles.has_row(*row))
                .map(|row| row - row % tile)
                .filter(|first| state.slot_tile(*first).is_none())
                .collect::<Vec<_>>();
            absent.sort_unstable();
            absent.dedup();
            // Once a step named rows the slots are the steps'.
            let free = match state.step {
                0 => self.slot_tiles - state.seeded,
                _ => 0,
            };
            absent.truncate(free);
            let taken = (state.seeded..state.seeded + absent.len()).collect::<Vec<_>>();
            state.seeded += absent.len();
            (absent, taken)
        };
        // More tiles than a step brings (the load's) are staged in a tensor
        // of their own, freed once their conversion completes: the load
        // waits for it, before any step.
        let rows = absent.len() as u64 * tile;
        let mut seeding = match rows {
            0 => return Ok(()),
            rows => staging(charges, &self.slots, self.stored, rows)
                .map_err(|error| format!("device table staging: {error}"))?,
        };
        match self.bring(&absent, &taken, served, &mut seeding)? {
            Some(converted) => converted
                .wait()
                .map_err(|error| format!("device table: {error}")),
            None => Ok(()),
        }
    }

    /// The slots of `rows`, named by one step. The tiles of those the device
    /// does not hold are brought to it first, together; they take the place
    /// of tiles no step named since the clock last passed them, never of one
    /// this step names.
    fn slots(&self, rows: &[u64]) -> Result<Vec<i32>, String> {
        let tile = self.tile_rows();
        let (absent, taken) = {
            let mut guard = self.state();
            let state = &mut *guard;
            state.next_step();
            let (mut absent, mut held) = (Vec::new(), 0);
            for &row in rows {
                if !state.tiles.has_row(row) {
                    return Err(format!("table row {row} is outside the table"));
                }
                match state.slot_tile(row - row % tile) {
                    Some(slot) => {
                        state.tiles.use_slot(row);
                        state.served[slot] = true;
                        held += usize::from(
                            std::mem::replace(&mut state.named[slot], state.step) != state.step,
                        );
                    }
                    None => absent.push(row - row % tile),
                }
            }
            absent.sort_unstable();
            absent.dedup();
            if held + absent.len() > self.slot_tiles {
                return Err("a step names more rows than the device has slots for".into());
            }
            let mut taken = Vec::with_capacity(absent.len());
            for _ in &absent {
                let (slot, _) = state
                    .tiles
                    .free(|slot| state.named[slot] == state.step)
                    .ok_or("a streamed table found no slot for a step's row")?;
                state.named[slot] = state.step;
                taken.push(slot);
            }
            (absent, taken)
        };
        self.bring_staged(&absent, &taken, true)?;
        let state = self.state();
        if state.step == Self::KEPT_AFTER_STEPS {
            self.keep(&state);
        }
        rows.iter()
            .map(|row| {
                let slot = state
                    .slot_tile(row - row % tile)
                    .ok_or_else(|| format!("named row {row} is not held"))?;
                Ok((slot as u64 * tile + row % tile) as i32)
            })
            .collect()
    }

    /// Queue the table tiles of first rows `tiles` (ascending) into the
    /// regular slot tiles `taken` (released by the clock, or never given a
    /// tile), in table order into slots in slot order: tiles that follow one another
    /// are read together, and adjacent slots are filled together. `served`: a step named the tiles, now or when
    /// the table was last served. The tiles pass through the next of the
    /// table's stagings, whose last conversion completed (`FlightRing`):
    /// the stagings are as many as the brings the table's lanes have in
    /// flight, so it has, and the host never waits for the device.
    fn bring_staged(&self, tiles: &[u64], taken: &[usize], served: bool) -> Result<(), String> {
        if tiles.is_empty() {
            return Ok(());
        }
        assert!(
            tiles.len() as u64 * self.tile_rows() <= self.staging_rows,
            "a step brings at most a staging's rows: {} tiles of {} rows past {}",
            tiles.len(),
            self.tile_rows(),
            self.staging_rows
        );
        let mut ring = self
            .staging
            .lock()
            .expect("device table staging lock is never poisoned");
        let mut entry = ring
            .next()
            .map_err(|error| format!("device table: {error}"))?;
        if let Some(converted) = self.bring(tiles, taken, served, &mut entry.value().tensor)? {
            entry.submitted(converted);
        }
        Ok(())
    }

    /// [`Self::bring_staged`] through `staging`, of at least the tiles'
    /// rows; the completion of the conversion that reads it.
    fn bring(
        &self,
        tiles: &[u64],
        taken: &[usize],
        served: bool,
        staging: &mut seismic::Tensor,
    ) -> Result<Option<seismic::kernel::PendingDispatch>, String> {
        let device = |error: seismic::TensorError| format!("device table: {error}");
        let tile = self.tile_rows();
        let mut taken = taken.to_vec();
        taken.sort_unstable();
        let mut runs = Vec::new();
        let mut at = 0;
        while at < taken.len() {
            let run = (at..taken.len())
                .take_while(|next| taken[*next] == taken[at] + (*next - at))
                .count();
            let first = taken[at] as u64 * tile;
            runs.push(TileRun {
                tiles: &tiles[at..at + run],
                slots: self
                    .slots
                    .slice_leading(first, first + run as u64 * tile)
                    .map_err(device)?,
            });
            at += run;
        }
        let rows = tiles.len() as u64 * tile;
        let mut staged = staging.slice_leading(0, rows).map_err(device)?;
        let converted = self.source.bring(&runs, &mut staged)?;
        let mut state = self.state();
        if state.tiles.crowded() {
            state.tiles.rebuild();
        }
        for (first, slot) in tiles.iter().zip(&taken) {
            state.tiles.hold(*first, *slot, served);
            state.served[*slot] = served;
        }
        Ok(converted)
    }

    /// Keep the first row of every regular tile the device holds or brings
    /// that a step named, here or when the table was last served.
    fn keep(&self, state: &State) {
        let Some(kept) = &self.kept else {
            return;
        };
        let mut rows = (0..self.slot_tiles)
            .filter(|slot| state.served[*slot])
            .filter_map(|slot| state.tiles.held(slot))
            .collect::<Vec<_>>();
        rows.sort_unstable();
        kept.write(&rows);
    }
}

/// A staging tensor of `rows` rows of the table of `slots`, as `stored`.
fn staging(
    charges: &seismic::Charges,
    slots: &seismic::Tensor,
    stored: seismic::Element,
    rows: u64,
) -> Result<seismic::Tensor, seismic::TensorError> {
    let extents = std::iter::once(rows)
        .chain(slots.extents()[1..].iter().copied())
        .collect::<Vec<_>>();
    // SAFETY: a fill writes every row of its staging before the device
    // reads them.
    unsafe { seismic::Tensor::uninitialized(charges, stored, &extents) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic::{BackendName, Element};

    /// The three F32 values of table row `row`: `10·row + column`.
    fn row(row: u64) -> Vec<u8> {
        (0..3)
            .flat_map(|column| ((10 * row + column) as f32).to_le_bytes())
            .collect()
    }

    /// Writes each tile's rows into its slots at once; stores rows as they
    /// are held.
    struct Rows;

    impl TileSource for Rows {
        fn bring(
            &self,
            runs: &[TileRun<'_>],
            staging: &mut seismic::Tensor,
        ) -> Result<Option<seismic::kernel::PendingDispatch>, String> {
            let text = |error: seismic::TensorError| error.to_string();
            let bytes = runs
                .iter()
                .flat_map(|run| run.tiles.iter().flat_map(|tile| row(*tile)))
                .collect::<Vec<_>>();
            staging.write_from_host(&bytes).map_err(text)?;
            let mut staged = 0;
            for run in runs {
                let rows = run.tiles.len() as u64;
                let source = staging.slice_leading(staged, staged + rows).map_err(text)?;
                let bytes = source.read_to_host().map_err(|error| error.to_string())?;
                run.slots.clone().write_from_host(&bytes).map_err(text)?;
                staged += rows;
            }
            Ok(None)
        }
    }

    /// Eight three-column F32 rows held in four slots.
    fn device_table(kept: Option<&Path>) -> Arc<DeviceTable> {
        let catalog = seismic::Devices::discover(&[]).unwrap();
        let device = crate::test_support::open_backend(
            &catalog,
            seismic::testing::requested_backend().unwrap_or(BackendName::Cpu),
        )
        .unwrap();
        let charges = seismic::Charges::tally(&device);
        let table = DeviceTable::new(
            &charges,
            Element::f32(),
            Element::f32(),
            8,
            &[3],
            4,
            4,
            crate::planning::TableFlights {
                flights: crate::FlightDepth::SERIAL,
                lanes: 1,
                fronts: false,
            },
            DirectoryForm::Dense,
            Box::new(Rows),
            kept.map(|directory| KeptRows::of(directory, "table").unwrap()),
        )
        .unwrap();
        table.seed(&charges).unwrap();
        Arc::new(table)
    }

    fn slot(table: &DeviceTable, slot: u64) -> Vec<u8> {
        table
            .slots
            .slice_leading(slot, slot + 1)
            .unwrap()
            .read_to_host()
            .unwrap()
    }

    #[test]
    fn a_table_held_whole_gathers_by_row() {
        let table = ResidentTable::whole();
        assert_eq!((table.held_bytes(), table.staging_bytes()), (0, 0));
        assert_eq!(table.indices(&[5, 0, -1, 5]).unwrap(), [5, 0, -1, 5]);
        assert!(table.indices(&[-2]).is_err());
    }

    #[test]
    fn a_streamed_table_brings_rows_to_slots_and_replaces_the_ones_no_step_named_lately() {
        // Before the first step the slots hold the table's first rows,
        // which no step named.
        let streamed = device_table(None);
        assert_eq!(slot(&streamed, 2), row(2));
        let table = ResidentTable::streamed(streamed.clone());
        // Each in-flight launch and the one being encoded need one staging.
        assert_eq!((table.held_bytes(), table.staging_bytes()), (0, 2 * 4 * 12));

        // A step's rows gather by slot. An absent row replaces a row no
        // step named, once however often the step names it: the clock
        // reaches the last of the first rows, the least valuable, first.
        assert_eq!(table.indices(&[6, 1, 6]).unwrap(), [3, 1, 3]);
        assert_eq!(slot(&streamed, 3), row(6));

        // The row a step named (1) is passed over. A step's absent rows are
        // brought together.
        assert_eq!(table.indices(&[4, 5]).unwrap(), [0, 2]);
        assert_eq!(slot(&streamed, 0), row(4));
        assert_eq!(slot(&streamed, 2), row(5));

        // Every row was named since the clock last passed: it passes them
        // all once, and replaces the first it meets again that this step
        // does not name.
        assert_eq!(table.indices(&[1, 7]).unwrap(), [1, 3]);

        // A step that names more rows than there are slots, or a row
        // outside the table, changes nothing.
        assert!(table.indices(&[0, 1, 2, 3, 4]).is_err());
        assert!(table.indices(&[8]).is_err());
        assert!(table.indices(&[-2]).is_err());
        assert_eq!(table.indices(&[7, 4, 5, 1]).unwrap(), [3, 0, 2, 1]);
        // -1 names no row: it stays -1 and brings nothing, beside rows that
        // gather by slot.
        assert_eq!(table.indices(&[4, -1, 1, -1]).unwrap(), [0, -1, 1, -1]);
        assert_eq!(table.indices(&[-1, -1]).unwrap(), [-1, -1]);
        assert_eq!(slot(&streamed, 0), row(4));
    }

    #[test]
    fn selected_rows_are_resolved_before_gather_even_across_repeated_eviction() {
        let streamed = device_table(None);
        let table = ResidentTable::streamed(streamed.clone());
        for selected in [[1, 5, -1, 5], [6, 6, 2, 7], [5, 6, 0, 3], [3, 4, 6, 1]] {
            let indices = table.indices(&selected).unwrap();
            for (row_id, index) in selected.into_iter().zip(indices) {
                if row_id == -1 {
                    assert_eq!(index, -1);
                } else {
                    assert_eq!(slot(&streamed, index as u64), row(row_id as u64));
                }
            }
        }
    }

    #[test]
    fn the_rows_steps_named_are_held_first_the_next_time() {
        let kept =
            std::env::temp_dir().join(format!("magnitude-device-table-{}", std::process::id()));
        let file = KeptRows::of(&kept, "table").unwrap().path();
        let table = device_table(Some(&kept));
        crate::settle::owe_shared(Arc::downgrade(&table));
        let table = ResidentTable::streamed(table);
        table.indices(&[6, 1]).unwrap();
        // The rows are kept as the load settles, and once after its first
        // steps.
        assert!(!file.exists());
        for _ in 1..DeviceTable::KEPT_AFTER_STEPS {
            table.indices(&[1]).unwrap();
        }
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "2 1 6\n");
        table.indices(&[3]).unwrap();
        crate::settle::settle();
        drop(table);
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "3 1 3 6\n");
        // A file torn short, or of rows another count than it states, keeps
        // none.
        let kept_rows = KeptRows::of(&kept, "table").unwrap();
        for torn in ["3 1 3 6", "3 1 3\n", "1 3 6"] {
            std::fs::write(&file, torn).unwrap();
            assert_eq!(kept_rows.read(), Vec::<u64>::new(), "{torn:?}");
        }
        std::fs::write(&file, "3 1 3 6\n").unwrap();
        assert_eq!(kept_rows.read(), [1, 3, 6]);

        // The kept rows take the first slots.
        let table = ResidentTable::streamed(device_table(Some(&kept)));
        assert_eq!(table.indices(&[1, 3, 6, 0]).unwrap(), [0, 1, 2, 3]);
        drop(table);
        std::fs::remove_dir_all(kept).unwrap();
    }

    #[test]
    fn hold_places_preserves_capacity_refusal_and_leaves_ring_atomic() {
        if let Some(requested) = seismic::testing::requested_backend() {
            if requested != BackendName::Cpu {
                seismic::testing::record_selected_none(requested);
                return;
            }
        }
        let catalog = seismic::Devices::discover(&[]).unwrap();
        let device = crate::test_support::open_backend(&catalog, BackendName::Cpu).unwrap();
        let charges = seismic::Charges::tally(&device);
        let table = DeviceTable::new(
            &charges,
            Element::f32(),
            Element::f32(),
            8,
            &[3],
            4,
            4,
            crate::planning::TableFlights {
                flights: crate::FlightDepth::SERIAL,
                lanes: 1,
                fronts: false,
            },
            DirectoryForm::Dense,
            Box::new(Rows),
            None,
        )
        .unwrap();
        let floor_len = table.staging.lock().unwrap().len();
        let one_staging = table.staging_bytes(1).unwrap() / floor_len as u64;
        // Room for one additional staging, short of the stagings three places add.
        let tally = seismic::memory::Tally::limited(seismic::StoreIdentity::HostRam, one_staging);
        let tight = device.charges_in(seismic::Contract::DeviceOnly, Arc::new(tally.clone()));
        let error = table
            .hold_places(&tight, 3)
            .expect_err("tight tally refuses staging growth");
        assert!(
            matches!(error, seismic::TensorError::Execution(ref execution) if execution.capacity_refusal().is_some()),
            "capacity refusal must be preserved as TensorError, got: {error}"
        );
        assert_eq!(
            table.staging.lock().unwrap().len(),
            floor_len,
            "failed growth leaves the floor ring untouched"
        );
        assert_eq!(
            tally.held(),
            0,
            "partially allocated stagings are dropped on failure"
        );
    }

    #[test]
    fn hold_places_and_release_preserve_floor_after_rotation_and_intermediate_shrink() {
        if let Some(requested) = seismic::testing::requested_backend() {
            if requested != BackendName::Cpu {
                seismic::testing::record_selected_none(requested);
                return;
            }
        }
        let catalog = seismic::Devices::discover(&[]).unwrap();
        let device = crate::test_support::open_backend(&catalog, BackendName::Cpu).unwrap();
        let floor_tally = Arc::new(seismic::memory::Tally::unbounded(
            seismic::StoreIdentity::HostRam,
        ));
        let floor_charges = device.charges_in(seismic::Contract::DeviceOnly, floor_tally.clone());
        let table = DeviceTable::new(
            &floor_charges,
            Element::f32(),
            Element::f32(),
            8,
            &[3],
            4,
            4,
            crate::planning::TableFlights {
                flights: crate::FlightDepth::SERIAL,
                lanes: 1,
                fronts: false,
            },
            DirectoryForm::Dense,
            Box::new(Rows),
            None,
        )
        .unwrap();
        let table = Arc::new(table);
        let resident = ResidentTable::streamed(table.clone());
        let floor_len = table.staging.lock().unwrap().len();
        let floor_held_initial = floor_tally.held();

        // Grow to places=4 under a separate class tally.
        let class_tally = Arc::new(seismic::memory::Tally::unbounded(
            seismic::StoreIdentity::HostRam,
        ));
        let class_charges = device.charges_in(seismic::Contract::DeviceOnly, class_tally.clone());
        table.hold_places(&class_charges, 4).unwrap();
        let places4_len = table.staging.lock().unwrap().len();
        assert!(places4_len > floor_len);
        let class_full = class_tally.held();
        assert!(class_full > 0, "class stagings must charge class tally");

        // Rotate the ring so floor stagings sit at the front and class stagings
        // at the back (the order naive `FlightRing::resize` would drop!).
        for row in [0i32, 2, 4, 6, 0, 2] {
            let _ = resident.indices(&[row]).unwrap();
        }

        // Shrink to an intermediate class (`places=2`) through `install_places`.
        table.hold_places(&class_charges, 2).unwrap();
        let places2_len = table.staging.lock().unwrap().len();
        assert!(places2_len >= floor_len && places2_len < places4_len);
        assert_eq!(
            floor_tally.held(),
            floor_held_initial,
            "intermediate shrink must never drop floor stagings"
        );
        assert_eq!(
            table
                .staging
                .lock()
                .unwrap()
                .values()
                .filter(|s| s.floor)
                .count(),
            floor_len,
            "all floor stagings must survive intermediate shrink"
        );
        assert!(
            class_tally.held() <= class_full,
            "intermediate shrink must not grow class charge"
        );
        if places2_len > floor_len {
            assert!(
                class_tally.held() > 0,
                "remaining class stagings keep class tally live"
            );
        }

        // Shrink back to floor (`release_places`): all class charge drops to 0,
        // all floor stagings remain intact.
        table.release_places();
        assert_eq!(table.staging.lock().unwrap().len(), floor_len);
        assert!(table.staging.lock().unwrap().values().all(|s| s.floor));
        assert_eq!(floor_tally.held(), floor_held_initial);
        assert_eq!(class_tally.held(), 0);
    }

    /// Exercises `8 -> smaller (4) -> 1 (via take_places) -> 8` after ring
    /// rotation, verifying both floor identity preservation and clear
    /// separation between detaching class stagings from the ring and
    /// releasing their ledger bytes when the off-thread drop runs.
    #[test]
    fn take_places_preserves_floor_and_separates_off_thread_drop_across_8_4_1_8() {
        if let Some(requested) = seismic::testing::requested_backend() {
            if requested != BackendName::Cpu {
                seismic::testing::record_selected_none(requested);
                return;
            }
        }
        let catalog = seismic::Devices::discover(&[]).unwrap();
        let device = crate::test_support::open_backend(&catalog, BackendName::Cpu).unwrap();
        let floor_tally = Arc::new(seismic::memory::Tally::unbounded(
            seismic::StoreIdentity::HostRam,
        ));
        let floor_charges = device.charges_in(seismic::Contract::DeviceOnly, floor_tally.clone());
        let table = DeviceTable::new(
            &floor_charges,
            Element::f32(),
            Element::f32(),
            16,
            &[3],
            4,
            4,
            crate::planning::TableFlights {
                flights: crate::FlightDepth::SERIAL,
                lanes: 1,
                fronts: false,
            },
            DirectoryForm::Dense,
            Box::new(Rows),
            None,
        )
        .unwrap();
        let table = Arc::new(table);
        let resident = ResidentTable::streamed(table.clone());
        let floor_len = table.staging.lock().unwrap().len();
        let floor_held_initial = floor_tally.held();

        let class_tally = Arc::new(seismic::memory::Tally::unbounded(
            seismic::StoreIdentity::HostRam,
        ));
        let class_charges = device.charges_in(seismic::Contract::DeviceOnly, class_tally.clone());

        // 1 -> 8
        table.hold_places(&class_charges, 8).unwrap();
        let places8_len = table.staging.lock().unwrap().len();
        assert!(places8_len > floor_len);
        let class_8_held = class_tally.held();
        assert!(class_8_held > 0);

        // Rotate so floor stagings sit at the front of the ring.
        for row in [0i32, 2, 4, 6, 8, 10, 0, 2] {
            let _ = resident.indices(&[row]).unwrap();
        }

        // 8 -> 4 (smaller install): floor preserved intact.
        table.hold_places(&class_charges, 4).unwrap();
        let places4_len = table.staging.lock().unwrap().len();
        assert!(places4_len > floor_len && places4_len < places8_len);
        assert_eq!(floor_tally.held(), floor_held_initial);
        assert_eq!(
            table
                .staging
                .lock()
                .unwrap()
                .values()
                .filter(|s| s.floor)
                .count(),
            floor_len
        );
        let class_4_held = class_tally.held();
        assert!(class_4_held > 0 && class_4_held <= class_8_held);

        // Rotate again before detaching to floor (`4 -> 1` via `take_places`).
        for row in [0i32, 2, 4, 6] {
            let _ = resident.indices(&[row]).unwrap();
        }
        let detached = table.take_places();
        assert_eq!(detached.len(), places4_len - floor_len);
        assert_eq!(table.staging.lock().unwrap().len(), floor_len);
        assert!(table.staging.lock().unwrap().values().all(|s| s.floor));
        assert_eq!(
            floor_tally.held(),
            floor_held_initial,
            "floor must never be detached"
        );
        // Off-thread drop separation: ring is already at floor, yet ledger bytes
        // stay charged to `class_tally` until the async release worker drops `detached`.
        assert_eq!(
            class_tally.held(),
            class_4_held,
            "ledger bytes must stay held until detached tensors actually drop"
        );
        drop(detached);
        assert_eq!(
            class_tally.held(),
            0,
            "dropping detached class stagings returns all class ledger bytes"
        );
        assert_eq!(floor_tally.held(), floor_held_initial);

        // 1 -> 8 (regrow cleanly after off-thread drop).
        table.hold_places(&class_charges, 8).unwrap();
        assert_eq!(table.staging.lock().unwrap().len(), places8_len);
        assert_eq!(
            table
                .staging
                .lock()
                .unwrap()
                .values()
                .filter(|s| s.floor)
                .count(),
            floor_len
        );
        assert_eq!(floor_tally.held(), floor_held_initial);
        assert_eq!(class_tally.held(), class_8_held);
    }
}
