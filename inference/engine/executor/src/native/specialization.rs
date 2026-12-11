//! Kernel specialization and compilation through the single Seismic compiler route.
//!
//! Every entry is specialized from its model-derived static dimensions and
//! served runtime row range, then compiled via
//! [`seismic::BoundEntry::prepare_from_logical_entry`]. There is no legacy
//! authored-kernel fallback and no empirical auto-tuner.

use super::tuning::{EntryTuning, ModelInputs};
use super::{CatalogFailure, RangedKernels};
use seismic::{
    BackendName, BoundEntry, Device, Entry, KernelRequest, NativeKernel, NativeSpecialization,
};
use std::ops::Range;

/// Prepare `entry` at `specialization` on `device` through the Seismic compiler.
pub(crate) fn prepare_entry<E: Entry>(
    device: &Device,
    entry: BoundEntry<E>,
    specialization: &NativeSpecialization,
) -> Result<NativeKernel<E>, seismic::LoadError> {
    prepare_entry_for_rows(device, entry, specialization, None)
}

/// Prepare `entry` at `specialization` on `device` through the Seismic compiler,
/// forwarding `rows` (the half-open runtime row range `lo..hi_excl` served by
/// this kernel) to derive the scheduler's representative `batch_m` whenever `"M"`
/// is not statically fixed.
pub(crate) fn prepare_entry_for_rows<E: Entry>(
    device: &Device,
    entry: BoundEntry<E>,
    specialization: &NativeSpecialization,
    rows: Option<&Range<u64>>,
) -> Result<NativeKernel<E>, seismic::LoadError> {
    let (batch_m, options) = schedule_inputs(specialization, rows, *device.target_physics());
    let lowering_ctx = seismic::LoweringContext::default();
    let (kernel, _artifact) = entry.prepare_from_logical_entry(
        device,
        specialization,
        seismic::AdmitContract::Standard,
        batch_m,
        &options,
        &lowering_ctx,
    )?;
    Ok(kernel)
}

/// Build the `(batch_m, ScheduleProgramOptions)` handoff for Seismic
/// compilation from a specialization's static `"M"` (when fixed) and its
/// served runtime row range `rows` (`lo..hi_excl`).
pub(crate) fn schedule_inputs(
    specialization: &NativeSpecialization,
    rows: Option<&Range<u64>>,
    physics: seismic::TargetPhysics,
) -> (u32, seismic::ScheduleProgramOptions) {
    if let Some(m) = specialization
        .statics()
        .get("M")
        .copied()
        .and_then(|m| u32::try_from(m).ok())
        .filter(|&m| m > 0)
    {
        return (m, seismic::ScheduleProgramOptions::for_physics(physics));
    }
    let options = match rows {
        Some(range) => {
            seismic::ScheduleProgramOptions::for_physics(physics).with_row_range(range.clone())
        }
        None => seismic::ScheduleProgramOptions::for_physics(physics),
    };
    (1, options)
}

/// Partition `served` along `seismic-schedule`'s canonical decode/prefill row
/// regime cuts (`ScheduleProgramOptions::canonical_row_regime_cuts`) into
/// ascending non-empty half-open sub-ranges.
pub(crate) fn canonical_row_ranges(served: Range<u64>) -> Vec<Range<u64>> {
    assert!(
        served.start < served.end,
        "served row range must be non-empty: {served:?}"
    );
    let cuts = seismic::ScheduleProgramOptions::canonical_row_regime_cuts();
    let mut ranges = Vec::with_capacity(cuts.len() + 1);
    let mut start = served.start;
    for &cut in cuts {
        if start < cut && cut < served.end {
            ranges.push(start..cut);
            start = cut;
        }
    }
    ranges.push(start..served.end);
    ranges
}

/// Memoization key for [`BoundEntry::derive_row_ranges`] within a single
/// device's specialization walk (and across Pass 1 [`Mode::Collect`] into
/// Pass 3 [`Mode::ServePrepared`]).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct RowRangeCacheKey {
    type_id: std::any::TypeId,
    request: KernelRequest,
    served: Range<u64>,
}

pub(super) struct Specializer<'a> {
    backend: BackendName,
    tensor_operations: bool,
    mode: Mode<'a>,
    row_ranges: std::cell::RefCell<std::collections::HashMap<RowRangeCacheKey, Vec<Range<u64>>>>,
}

enum Mode<'a> {
    /// Prepare each entry directly on the device.
    Prepare(&'a Device),
    /// Pass 1 of parallel preparation: walk the plan without compiling,
    /// collecting every unique entry specialization for parallel formation.
    Collect(&'a Device, CollectedEntries<'a>),
    /// Pass 3 assembly of parallel preparation: serve every entry in
    /// deterministic walk order from the kernels formed in parallel.
    ServePrepared(&'a Device, &'a PreparedKernels),
    /// A listing names the request of every entry the walk would prepare,
    /// without a device; every entry comes back `None`.
    List(Vec<KernelRequest>),
}

/// Canonical identity of one prepared kernel across a two-pass parallel
/// preparation walk.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct PreparedKey {
    type_id: std::any::TypeId,
    request: KernelRequest,
    specialization: NativeSpecialization,
    rows: Option<Range<u64>>,
}

impl PreparedKey {
    fn of<E: Entry>(
        backend: BackendName,
        entry: &BoundEntry<E>,
        specialization: &NativeSpecialization,
        rows: Option<&Range<u64>>,
    ) -> Self {
        Self {
            type_id: std::any::TypeId::of::<E>(),
            request: entry.request(backend, specialization),
            specialization: specialization.clone(),
            rows: rows.cloned(),
        }
    }
}

type PreparedFormation<'a> =
    Box<dyn FnOnce() -> Result<Box<dyn std::any::Any + Send>, CatalogFailure> + Send + 'a>;

struct CollectedFormation<'a> {
    key: PreparedKey,
    tuned: bool,
    order: usize,
    form: std::sync::Mutex<Option<PreparedFormation<'a>>>,
}

/// Unique kernel formations gathered during Pass 1 of parallel
/// `prepare_programs`, deduplicated by [`PreparedKey`] before any backend
/// compiler runs.
#[derive(Default)]
pub(super) struct CollectedEntries<'a> {
    seen: std::collections::HashSet<PreparedKey>,
    formations: Vec<CollectedFormation<'a>>,
    row_ranges: std::collections::HashMap<RowRangeCacheKey, Vec<Range<u64>>>,
}

/// Kernels formed in parallel during Pass 2, keyed by [`PreparedKey`] for
/// O(1) deterministic assembly in Pass 3.
#[derive(Default)]
pub(super) struct PreparedKernels {
    entries: std::collections::HashMap<PreparedKey, Box<dyn std::any::Any + Send>>,
    row_ranges: std::collections::HashMap<RowRangeCacheKey, Vec<Range<u64>>>,
}

impl PreparedKernels {
    fn get<E: Entry>(&self, key: &PreparedKey) -> Option<NativeKernel<E>> {
        self.entries.get(key).map(|boxed| {
            boxed
                .downcast_ref::<NativeKernel<E>>()
                .expect("PreparedKey includes TypeId::of::<E>()")
                .clone()
        })
    }
}

impl<'a> CollectedEntries<'a> {
    fn add<E: Entry>(
        &mut self,
        device: &'a Device,
        entry: BoundEntry<E>,
        bindings: &str,
        specialization: NativeSpecialization,
        tuned: bool,
        rows: Option<Range<u64>>,
    ) {
        let key = PreparedKey::of(device.backend(), &entry, &specialization, rows.as_ref());
        if !self.seen.insert(key.clone()) {
            return;
        }
        let order = self.formations.len();
        let bindings = bindings.to_owned();
        let form: PreparedFormation<'a> = Box::new(move || {
            let kernel = prepare_program_for_rows(device, entry, &specialization, rows.as_ref())
                .map_err(|error| failure(E::NAME, &bindings, prepare_error_detail(E::NAME, error)))?;
            Ok(Box::new(kernel))
        });
        self.formations.push(CollectedFormation {
            key,
            tuned,
            order,
            form: std::sync::Mutex::new(Some(form)),
        });
    }

    pub fn len(&self) -> usize {
        self.formations.len()
    }

    pub fn is_empty(&self) -> bool {
        self.formations.is_empty()
    }

    pub fn form_all(self, device: &Device) -> Result<PreparedKernels, CatalogFailure> {
        self.form_all_with_room(device, None)
    }

    pub fn form_all_with_room(
        mut self,
        device: &Device,
        room: Option<&dyn super::tuning::TuningRoom>,
    ) -> Result<PreparedKernels, CatalogFailure> {
        let row_ranges = std::mem::take(&mut self.row_ranges);
        if self.formations.is_empty() {
            return Ok(PreparedKernels {
                entries: std::collections::HashMap::new(),
                row_ranges,
            });
        }
        if self.formations.len() == 1 {
            let _narrowed_store = room.map(|_| device.narrow_store_persistence(1));
            let item = self.formations.pop().expect("len == 1");
            let form = item
                .form
                .into_inner()
                .expect("formation slot is never poisoned")
                .expect("formation runs once");
            let kernel = form()?;
            let mut entries = std::collections::HashMap::with_capacity(1);
            entries.insert(item.key, kernel);
            return Ok(PreparedKernels {
                entries,
                row_ranges,
            });
        }
        self.formations.sort_by_key(|item| (!item.tuned, item.order));
        let workers = device
            .workers()
            .unwrap_or_else(|| std::sync::Arc::new(seismic::Workers::of_the_host()));
        let mut results = Vec::with_capacity(self.formations.len());
        if let Some(room) = room {
            let mut compile_host_bytes = 0u64;
            while results.len() < self.formations.len() {
                let observed = results.len();
                let now = room.now(device);
                let free_bytes = if now.host_shared {
                    now.host_bytes.min(now.device_bytes)
                } else {
                    now.host_bytes
                };
                let affordable = if compile_host_bytes == 0 {
                    1
                } else {
                    (free_bytes / compile_host_bytes) as usize
                };
                let threads = affordable
                    .max(1)
                    .min(observed.max(1))
                    .min(self.formations.len() - observed);
                let narrowed = workers.narrowed(threads);
                let narrowed_store = device.narrow_store_persistence(threads);
                let before = super::tuning::host_room();
                let lowest = std::sync::atomic::AtomicU64::new(u64::MAX);
                let wave = &self.formations[observed..observed + threads];
                results.extend(workers.each(wave, |item| {
                    let form = item
                        .form
                        .lock()
                        .expect("formation slot is never poisoned")
                        .take()
                        .expect("each formation runs once");
                    let outcome = form();
                    lowest.fetch_min(
                        super::tuning::host_room(),
                        std::sync::atomic::Ordering::Relaxed,
                    );
                    (item.order, item.key.clone(), outcome)
                }));
                drop(narrowed);
                drop(narrowed_store);
                let lowest = Some(lowest.into_inner()).filter(|v| *v != u64::MAX);
                if let Some(held) = super::tuning::compile_wave_price(before, lowest, threads) {
                    compile_host_bytes = compile_host_bytes.max(held);
                }
                let _ = seismic::return_freed_pages();
            }
        } else {
            results.extend(workers.each(&self.formations, |item| {
                let form = item
                    .form
                    .lock()
                    .expect("formation slot is never poisoned")
                    .take()
                    .expect("each formation runs once");
                (item.order, item.key.clone(), form())
            }));
        }
        results.sort_by_key(|(order, _, _)| *order);
        let mut entries = std::collections::HashMap::with_capacity(results.len());
        for (_, key, outcome) in results {
            entries.insert(key, outcome?);
        }
        Ok(PreparedKernels {
            entries,
            row_ranges,
        })
    }
}

/// Model inputs carried by a preparation or listing walk.
pub(super) struct Tuning<'a> {
    model: ModelInputs<'a>,
    device: Option<Device>,
}

impl<'a> Tuning<'a> {
    pub fn serve(model: ModelInputs<'a>, device: Device) -> Self {
        Self {
            model,
            device: Some(device),
        }
    }

    pub fn listing(model: ModelInputs<'a>) -> Self {
        Self {
            model,
            device: None,
        }
    }

    pub fn set_invocations(
        &mut self,
        _current: crate::programs::invocation_demand::InvocationCounts,
        _repeat_case: bool,
    ) {
    }

    pub fn swap_invocations(
        &mut self,
        _current: crate::programs::invocation_demand::InvocationCounts,
        _repeat_case: bool,
    ) -> Option<(crate::programs::invocation_demand::InvocationCounts, bool)> {
        None
    }

    pub fn device(&self) -> Option<Device> {
        self.device.clone()
    }

    pub fn model(&self) -> ModelInputs<'a> {
        self.model
    }
}

pub(super) fn prepare_program_for_rows<E: Entry>(
    device: &Device,
    entry: BoundEntry<E>,
    specialization: &NativeSpecialization,
    rows: Option<&Range<u64>>,
) -> Result<NativeKernel<E>, seismic::LoadError> {
    const {
        assert!(
            E::NATIVE_SCALAR_RESULT_BYTES == 0,
            "a program entry has no scalar results"
        )
    };
    prepare_entry_for_rows(device, entry, specialization, rows)
}

pub(super) fn prepare_error_detail(entry: &'static str, error: seismic::LoadError) -> String {
    format!("Seismic compiler preparation failed for `{entry}`: {error}")
}

fn failure(entry: &'static str, bindings: &str, outcome: String) -> CatalogFailure {
    CatalogFailure::Preparation {
        entry,
        bindings: bindings.to_owned(),
        outcome,
    }
}

/// Resolve static dimensions for `entry` directly from its logical
/// [`seismic::lang::checked::EntryInfo::dimensions`].
pub(crate) fn logical_statics<E: Entry>(
    _entry: &BoundEntry<E>,
    bindings: &str,
    values: &[(&str, u64)],
) -> Result<NativeSpecialization, CatalogFailure> {
    let module = E::module().map_err(|error| failure(E::NAME, bindings, error.to_string()))?;
    let info = module
        .checked()
        .entries()
        .iter()
        .find(|candidate| candidate.name == E::NAME)
        .expect("resolved entry belongs to its module");
    let mut specialization = NativeSpecialization::new();
    for (name, value) in values {
        if info.dimensions.iter().any(|dim| dim == name) {
            specialization = specialization.with_static((*name).to_owned(), *value);
        }
    }
    Ok(specialization)
}

/// Resolve static dimensions for `entry` on `backend`.
pub(crate) fn entry_statics<E: Entry>(
    _backend: BackendName,
    entry: &BoundEntry<E>,
    bindings: &str,
    values: &[(&str, u64)],
) -> Result<NativeSpecialization, CatalogFailure> {
    logical_statics(entry, bindings, values)
}

impl<'a> Specializer<'a> {
    #[cfg(test)]
    pub fn new(device: &'a Device) -> Self {
        Self {
            backend: device.backend(),
            tensor_operations: device.forms_tensor_operations(),
            mode: Mode::Prepare(device),
            row_ranges: std::cell::RefCell::default(),
        }
    }

    pub fn collect(device: &'a Device) -> Self {
        Self {
            backend: device.backend(),
            tensor_operations: device.forms_tensor_operations(),
            mode: Mode::Collect(device, CollectedEntries::default()),
            row_ranges: std::cell::RefCell::default(),
        }
    }

    pub fn into_collected(self) -> CollectedEntries<'a> {
        match self.mode {
            Mode::Collect(_, mut collected) => {
                collected.row_ranges = self.row_ranges.into_inner();
                collected
            }
            Mode::Prepare(..) | Mode::ServePrepared(..) | Mode::List(..) => {
                panic!("only a collecting specializer holds collected entries")
            }
        }
    }

    pub fn from_prepared(device: &'a Device, prepared: &'a PreparedKernels) -> Self {
        Self {
            backend: device.backend(),
            tensor_operations: device.forms_tensor_operations(),
            mode: Mode::ServePrepared(device, prepared),
            row_ranges: std::cell::RefCell::default(),
        }
    }

    pub fn list(backend: BackendName) -> Self {
        Self {
            backend,
            tensor_operations: backend == BackendName::Metal,
            mode: Mode::List(Vec::new()),
            row_ranges: std::cell::RefCell::default(),
        }
    }

    pub fn backend(&self) -> BackendName {
        self.backend
    }

    pub fn forms_tensor_operations(&self) -> bool {
        self.tensor_operations
    }

    pub fn into_requests(self) -> Vec<KernelRequest> {
        match self.mode {
            Mode::List(requests) => requests,
            Mode::Prepare(..) | Mode::Collect(..) | Mode::ServePrepared(..) => {
                panic!("only a listing names requests")
            }
        }
    }

    fn form<E: Entry>(
        &mut self,
        entry: BoundEntry<E>,
        bindings: &str,
        specialization: &NativeSpecialization,
        tuned: bool,
        rows: Option<&Range<u64>>,
    ) -> Result<Option<NativeKernel<E>>, CatalogFailure> {
        match &mut self.mode {
            Mode::Prepare(device) => prepare_program_for_rows(device, entry, specialization, rows)
                .map(Some)
                .map_err(|error| failure(E::NAME, bindings, prepare_error_detail(E::NAME, error))),
            Mode::Collect(device, collected) => {
                collected.add(
                    *device,
                    entry,
                    bindings,
                    specialization.clone(),
                    tuned,
                    rows.cloned(),
                );
                Ok(None)
            }
            Mode::ServePrepared(device, prepared) => {
                let key = PreparedKey::of(device.backend(), &entry, specialization, rows);
                let kernel = prepared.get::<E>(&key).unwrap_or_else(|| {
                    panic!(
                        "ServePrepared invariant violation: entry `{}` ({bindings}) was not collected in Pass 1 (key={key:?})",
                        E::NAME,
                    )
                });
                Ok(Some(kernel))
            }
            Mode::List(requests) => {
                requests.push(entry.request(self.backend, specialization));
                Ok(None)
            }
        }
    }

    pub(super) fn is_forming_or_collecting(&self) -> bool {
        matches!(
            self.mode,
            Mode::Prepare(..) | Mode::Collect(..) | Mode::ServePrepared(..)
        )
    }

    pub(super) fn form_with_specialization<E: Entry>(
        &mut self,
        entry: BoundEntry<E>,
        bindings: &str,
        specialization: &NativeSpecialization,
        tuned: bool,
        rows: Option<&Range<u64>>,
    ) -> Result<Option<NativeKernel<E>>, CatalogFailure> {
        self.form(entry, bindings, specialization, tuned, rows)
    }

    pub fn fixed<E: seismic::Untuned>(
        &mut self,
        bindings: &str,
        values: &[(&str, u64)],
        entry: BoundEntry<E>,
    ) -> Result<Option<NativeKernel<E>>, CatalogFailure> {
        self.fixed_with_rows(bindings, values, entry, None)
    }

    pub fn fixed_for_rows<E: seismic::Untuned>(
        &mut self,
        bindings: &str,
        values: &[(&str, u64)],
        entry: BoundEntry<E>,
        rows: &Range<u64>,
    ) -> Result<Option<NativeKernel<E>>, CatalogFailure> {
        self.fixed_with_rows(bindings, values, entry, Some(rows))
    }

    fn fixed_with_rows<E: seismic::Untuned>(
        &mut self,
        bindings: &str,
        values: &[(&str, u64)],
        entry: BoundEntry<E>,
        rows: Option<&Range<u64>>,
    ) -> Result<Option<NativeKernel<E>>, CatalogFailure> {
        let specialization = logical_statics(&entry, bindings, values)?;
        self.form(entry, bindings, &specialization, false, rows)
    }

    pub fn at_defaults<E: Entry>(
        &mut self,
        bindings: &str,
        values: &[(&str, u64)],
        entry: BoundEntry<E>,
    ) -> Result<Option<NativeKernel<E>>, CatalogFailure> {
        let specialization = logical_statics(&entry, bindings, values)?;
        self.form(entry, bindings, &specialization, false, None)
    }

    pub fn tuned<T: EntryTuning>(
        &mut self,
        tuning: &mut Tuning<'_>,
        case: &T,
    ) -> Result<Option<NativeKernel<T::Entry>>, CatalogFailure> {
        self.tuned_with_rows(tuning, case, None)
    }

    pub fn tuned_for_rows<T: EntryTuning>(
        &mut self,
        tuning: &mut Tuning<'_>,
        case: &T,
        rows: &Range<u64>,
    ) -> Result<Option<NativeKernel<T::Entry>>, CatalogFailure> {
        self.tuned_with_rows(tuning, case, Some(rows))
    }

    fn tuned_with_rows<T: EntryTuning>(
        &mut self,
        tuning: &mut Tuning<'_>,
        case: &T,
        rows: Option<&Range<u64>>,
    ) -> Result<Option<NativeKernel<T::Entry>>, CatalogFailure> {
        let specialization = self.case_logical_statics(tuning, case)?;
        self.form(case.entry(), &case.bindings(), &specialization, false, rows)
    }

    fn case_logical_statics<T: EntryTuning>(
        &self,
        tuning: &Tuning<'_>,
        case: &T,
    ) -> Result<NativeSpecialization, CatalogFailure> {
        let entry_name = <T::Entry as Entry>::NAME;
        let bindings = case.bindings();
        let values = case
            .statics(&tuning.model())
            .map_err(|outcome| failure(entry_name, &bindings, outcome))?;
        logical_statics(&case.entry(), &bindings, &values)
    }

    pub fn tuned_ranges<T: EntryTuning>(
        &mut self,
        tuning: &mut Tuning<'_>,
        served: Range<u64>,
        case: T,
    ) -> Result<Option<RangedKernels<T::Entry>>, CatalogFailure> {
        let ranges = self.partition(tuning, served, &case)?;
        let specialization = self.case_logical_statics(tuning, &case)?;
        let bindings = case.bindings();
        let mut parts = Vec::with_capacity(ranges.len());
        for rows in ranges {
            parts.push(
                self.form(case.entry(), &bindings, &specialization, false, Some(&rows))?
                    .map(|kernel| (rows, kernel)),
            );
        }
        Ok(parts
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .map(RangedKernels::new))
    }

    pub fn tuned_ranges_following<T: EntryTuning, P: EntryTuning>(
        &mut self,
        tuning: &mut Tuning<'_>,
        served: Range<u64>,
        case: T,
        _prerequisite: P,
    ) -> Result<Option<RangedKernels<T::Entry>>, CatalogFailure> {
        self.tuned_ranges(tuning, served, case)
    }

    pub fn tuned_following<T: EntryTuning, P: EntryTuning>(
        &mut self,
        tuning: &mut Tuning<'_>,
        case: &T,
        _prerequisite: &P,
    ) -> Result<Option<NativeKernel<T::Entry>>, CatalogFailure> {
        self.tuned(tuning, case)
    }

    fn partition<T: EntryTuning>(
        &self,
        tuning: &Tuning<'_>,
        served: Range<u64>,
        case: &T,
    ) -> Result<Vec<Range<u64>>, CatalogFailure> {
        if let Mode::Prepare(device)
        | Mode::Collect(device, _)
        | Mode::ServePrepared(device, _) = &self.mode
        {
            let statics = self.case_logical_statics(tuning, case)?;
            let entry = case.entry();
            let key = RowRangeCacheKey {
                type_id: std::any::TypeId::of::<T::Entry>(),
                request: entry.request(self.backend, &statics),
                served: served.clone(),
            };
            if let Mode::ServePrepared(_, prepared) = &self.mode {
                if let Some(cached) = prepared.row_ranges.get(&key) {
                    return Ok(cached.clone());
                }
            }
            if let Some(cached) = self.row_ranges.borrow().get(&key) {
                return Ok(cached.clone());
            }
            let options = seismic::ScheduleProgramOptions::for_physics(*device.target_physics());
            let ranges = entry
                .derive_row_ranges(
                    device,
                    &statics,
                    seismic::AdmitContract::Standard,
                    &options,
                    served,
                )
                .map_err(|error| {
                    failure(
                        <T::Entry as Entry>::NAME,
                        &case.bindings(),
                        prepare_error_detail(<T::Entry as Entry>::NAME, error),
                    )
                })?;
            self.row_ranges.borrow_mut().insert(key, ranges.clone());
            return Ok(ranges);
        }
        Ok(canonical_row_ranges(served))
    }
}
