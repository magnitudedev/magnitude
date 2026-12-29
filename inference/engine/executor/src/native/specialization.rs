//! The specialization each native entry is prepared with.
//!
//! A specialization fixes the entry's declared static dimensions to this
//! model's values and chooses its tuning parameters. An entry with tuning
//! parameters is tuned on the device when the program is prepared (see
//! `tuning`). Every entry has an implementation for every backend a device
//! can have: the kernels crate's build proves it, so preparation never meets
//! a missing one.

use super::tuning::ranged::{Ranged, row_cuts, row_ranges, union_range};
use super::tuning::{EntryTuning, ModelInputs, Tuner};
use super::{CatalogFailure, RangedKernels};
use seismic::{
    BackendName, BoundEntry, Device, Entry, KernelRequest, NativeImplementation, NativeKernel,
    NativeSpecialization, NativeSpecializationError,
};
use std::ops::Range;

type ImplementationCacheKey = (&'static str, Vec<(&'static str, seismic::Element)>);
pub(super) type PreparedKey = (
    &'static str,
    Vec<(&'static str, seismic::Element)>,
    NativeSpecialization,
);
pub(super) type PreparedKernelMap =
    std::collections::HashMap<PreparedKey, Box<dyn std::any::Any + Send>>;
pub(super) type PlannedFormation<'a> = Box<
    dyn FnOnce() -> Result<(PreparedKey, Box<dyn std::any::Any + Send>), CatalogFailure> + Send + 'a,
>;

pub(super) struct Specializer<'a> {
    backend: BackendName,
    /// Whether the device forms Metal tensor operations
    /// (`Device::forms_tensor_operations`).
    tensor_operations: bool,
    mode: Mode<'a>,
    /// Per-walk cache of device-bound implementations so repeated layers never
    /// re-clone and re-evaluate `native_implementation_at(...).at_device(...)`.
    implementations: std::cell::RefCell<
        std::collections::HashMap<ImplementationCacheKey, std::rc::Rc<seismic::OnDevice>>,
    >,
    /// Per-walk cache of already-verified `(entry, elements, specialization)`
    /// domain admissions so `domain_statics` does not repeat `walk_admissible`
    /// on identical layer/range statics.
    admitted_statics: std::cell::RefCell<std::collections::HashSet<PreparedKey>>,
    /// Per-walk cache of prepared `NativeKernel<E>` (`Arc`-backed) in
    /// `Mode::Prepare` so layers sharing an identical `(entry, elements,
    /// specialization)` reuse one prepared kernel without re-running
    /// `module.entry`, `InvocationContract`, or Metal/CUDA source rendering.
    prepared: PreparedKernelMap,
}

enum Mode<'a> {
    /// Prepare each entry on the device.
    Prepare(&'a Device),
    /// Walk the program through a serving tuner without compiling anything yet,
    /// collecting every unique `(entry, elements, specialization)` formation
    /// so they can be formed in parallel before assembling the typed catalog.
    Collect(&'a Device, PlannedFormations<'a>),
    /// A tuning count or census walks the program through its tuner; it
    /// forms nothing and every entry comes back `None`.
    Count(seismic::device::DeviceProperties),
    /// A search's count: as a count, and it collects every entry without
    /// tuning parameters for the search to form ([`UntunedEntries`]).
    CountUntuned(&'a Device, UntunedEntries<'a>),
    /// A listing names the request of every entry the walk would prepare,
    /// without a device; every entry comes back `None`.
    List(Vec<KernelRequest>),
}

/// Unique program formations collected during a serving walk so they can be
/// formed in parallel on `Workers` before assembling `NativePreparationCache`.
#[derive(Default)]
pub(super) struct PlannedFormations<'a> {
    seen: std::collections::HashSet<PreparedKey>,
    formations: Vec<PlannedFormation<'a>>,
}

impl<'a> PlannedFormations<'a> {
    fn add<E: Entry>(
        &mut self,
        device: &'a Device,
        entry: BoundEntry<E>,
        bindings: &str,
        specialization: &NativeSpecialization,
    ) {
        let key = (E::NAME, entry.elements().to_vec(), specialization.clone());
        if !self.seen.insert(key.clone()) {
            return;
        }
        let bindings = bindings.to_owned();
        let specialization = specialization.clone();
        self.formations.push(Box::new(move || {
            let kernel = prepare_program(device, entry, &specialization)
                .map_err(|error| failure(E::NAME, &bindings, error.to_string()))?;
            Ok((key, Box::new(kernel) as Box<dyn std::any::Any + Send>))
        }));
    }
}

/// The result of a `Mode::Collect` walk: its deduplicated formation closures
/// plus the specializer's warmed implementation/admission caches, ready to be
/// turned into a `Mode::Prepare` specializer once parallel formation finishes.
pub(super) struct CollectedSpecializer<'a> {
    device: &'a Device,
    backend: BackendName,
    tensor_operations: bool,
    implementations: std::cell::RefCell<
        std::collections::HashMap<ImplementationCacheKey, std::rc::Rc<seismic::OnDevice>>,
    >,
    admitted_statics: std::cell::RefCell<std::collections::HashSet<PreparedKey>>,
    formations: Vec<PlannedFormation<'a>>,
}

impl<'a> CollectedSpecializer<'a> {
    pub(super) fn take_formations(&mut self) -> Vec<PlannedFormation<'a>> {
        std::mem::take(&mut self.formations)
    }

    pub(super) fn into_prepare(self, prepared: PreparedKernelMap) -> Specializer<'a> {
        Specializer {
            backend: self.backend,
            tensor_operations: self.tensor_operations,
            mode: Mode::Prepare(self.device),
            implementations: self.implementations,
            admitted_statics: self.admitted_statics,
            prepared,
        }
    }
}

/// The formation of one entry without tuning parameters, on any thread:
/// its programs are formed as a load forms them and released.
pub(super) type UntunedFormation<'a> = Box<dyn FnOnce() -> Result<(), CatalogFailure> + Send + 'a>;

/// The entries without tuning parameters a search's count met, each request
/// once. The search forms them with its units' canonical programs, so the
/// load that follows it finds every program it prepares already formed
/// (kept by the toolchain's store and the driver's caches) instead of
/// forming them one at a time itself.
#[derive(Default)]
pub(super) struct UntunedEntries<'a> {
    requests: std::collections::HashSet<KernelRequest>,
    formations: Vec<UntunedFormation<'a>>,
}

impl<'a> UntunedEntries<'a> {
    fn add<E: Entry>(
        &mut self,
        device: &'a Device,
        entry: BoundEntry<E>,
        bindings: &str,
        specialization: NativeSpecialization,
    ) {
        if !self
            .requests
            .insert(entry.request(device.backend(), &specialization))
        {
            return;
        }
        let bindings = bindings.to_owned();
        self.formations.push(Box::new(move || {
            entry
                .prepare(device, &specialization)
                .map(drop)
                .map_err(|error| failure(E::NAME, &bindings, error.to_string()))
        }));
    }

    pub fn len(&self) -> usize {
        self.formations.len()
    }

    /// Every request formed by these entries' formations or by those of
    /// the rounds before them ([`Specializer::count_untuned`]).
    pub fn formed(&self) -> std::collections::HashSet<KernelRequest> {
        self.requests.clone()
    }

    pub fn into_formations(self) -> Vec<UntunedFormation<'a>> {
        self.formations
    }
}

/// What a walk consults for its tuned entries: each unit's launches for the
/// load's objective, and the objective with each term's time at the units'
/// defaults once measured ([`super::tuning::Objective`]).
#[derive(Clone, Debug, Default)]
pub(crate) struct InvocationDemand {
    pub units: std::collections::HashMap<
        super::tuning::DemandKey,
        crate::programs::invocation_demand::InvocationCounts,
    >,
    /// The union of reachable row-count ranges across all call sites sharing
    /// a base (unranged) tuning key `(entry, bindings, statics)`.
    pub served_rows: std::collections::HashMap<super::tuning::DemandKey, Range<u64>>,
    pub objective: super::tuning::Objective,
}

/// The device target a demand walk resolves prerequisite units against.
#[derive(Clone, Copy)]
enum DemandTarget<'a> {
    Device(&'a Device),
    #[cfg(test)]
    Properties(seismic::device::DeviceProperties),
}

impl DemandTarget<'_> {
    fn properties(self) -> seismic::device::DeviceProperties {
        match self {
            Self::Device(device) => *device.properties(),
            #[cfg(test)]
            Self::Properties(properties) => properties,
        }
    }

    fn device(self) -> Option<Device> {
        match self {
            Self::Device(device) => Some(device.clone()),
            #[cfg(test)]
            Self::Properties(_) => None,
        }
    }
}

pub(super) enum Tuning<'a> {
    /// A preparation's tuner, in its count, census or search phase.
    Tuner(Box<Tuner<'a>>),
    /// A listing's model: its entries' static values, and nothing to tune.
    Listing(ModelInputs<'a>),
    /// Metadata-only pass that collects the union of reachable served row
    /// ranges per base tuning key before demand collection partitions ranged
    /// units.
    ServedRanges {
        model: ModelInputs<'a>,
        served_rows: std::collections::HashMap<super::tuning::DemandKey, Range<u64>>,
    },
    /// Metadata-only call-site collection, before any search is opened. It
    /// walks the same preparation as the tuner, under the same settings, so
    /// every key it records is the key the tuner later looks up.
    Demand {
        model: ModelInputs<'a>,
        target: DemandTarget<'a>,
        invocations: InvocationDemand,
        current: crate::programs::invocation_demand::InvocationCounts,
        repeat_case: bool,
    },
}

impl<'a> Tuning<'a> {
    pub fn served_ranges(model: ModelInputs<'a>) -> Self {
        Self::ServedRanges {
            model,
            served_rows: Default::default(),
        }
    }

    pub fn into_served_rows(
        self,
    ) -> std::collections::HashMap<super::tuning::DemandKey, Range<u64>> {
        match self {
            Self::ServedRanges { served_rows, .. } => served_rows,
            _ => panic!("only a served-range walk collects served rows"),
        }
    }

    pub fn demand(
        model: ModelInputs<'a>,
        device: &'a Device,
        objective: super::tuning::Objective,
        served_rows: std::collections::HashMap<super::tuning::DemandKey, Range<u64>>,
    ) -> Self {
        Self::demand_for(model, DemandTarget::Device(device), objective, served_rows)
    }

    #[cfg(test)]
    pub(super) fn demand_properties(
        model: ModelInputs<'a>,
        properties: seismic::device::DeviceProperties,
        objective: super::tuning::Objective,
        served_rows: std::collections::HashMap<super::tuning::DemandKey, Range<u64>>,
    ) -> Self {
        Self::demand_for(
            model,
            DemandTarget::Properties(properties),
            objective,
            served_rows,
        )
    }

    fn demand_for(
        model: ModelInputs<'a>,
        target: DemandTarget<'a>,
        objective: super::tuning::Objective,
        served_rows: std::collections::HashMap<super::tuning::DemandKey, Range<u64>>,
    ) -> Self {
        Self::Demand {
            model,
            target,
            invocations: InvocationDemand {
                units: Default::default(),
                served_rows,
                objective,
            },
            current: Default::default(),
            repeat_case: true,
        }
    }

    pub fn effective_served(
        &self,
        base_key: &super::tuning::DemandKey,
        served: Range<u64>,
    ) -> Range<u64> {
        match self {
            Self::Tuner(tuner) => tuner.effective_served(base_key, served),
            Self::Demand { invocations, .. } => match invocations.served_rows.get(base_key) {
                Some(unioned) => union_range(unioned.clone(), served),
                None => served,
            },
            Self::Listing(_) | Self::ServedRanges { .. } => served,
        }
    }
    pub fn set_invocations(
        &mut self,
        current: crate::programs::invocation_demand::InvocationCounts,
        repeat_case: bool,
    ) {
        if let Self::Demand {
            current: active,
            repeat_case: repeat,
            ..
        } = self
        {
            *active = current;
            *repeat = repeat_case;
        }
    }
    pub fn swap_invocations(
        &mut self,
        current: crate::programs::invocation_demand::InvocationCounts,
        repeat_case: bool,
    ) -> Option<(crate::programs::invocation_demand::InvocationCounts, bool)> {
        match self {
            Self::Demand {
                current: active,
                repeat_case: repeat,
                ..
            } => Some((
                std::mem::replace(active, current),
                std::mem::replace(repeat, repeat_case),
            )),
            _ => None,
        }
    }
    pub fn into_invocations(self) -> InvocationDemand {
        match self {
            Self::Demand { invocations, .. } => invocations,
            _ => panic!("only a demand walk collects invocations"),
        }
    }

    fn record_demand<U: EntryTuning>(
        &mut self,
        case: &U,
        key: super::tuning::DemandKey,
        launches: usize,
    ) {
        let Self::Demand {
            model,
            invocations,
            current,
            repeat_case,
            ..
        } = self
        else {
            return;
        };
        let mut representatives = case
            .points(model.limits)
            .into_iter()
            .map(|point| point.rows)
            .collect::<Vec<_>>();
        representatives.sort_unstable();
        representatives.dedup();
        let calls = current
            .represented(|launch| case.invocation_rows(launch, &representatives))
            .scaled(if *repeat_case { launches } else { 1 });
        invocations.units.entry(key).or_default().add(&calls);
    }

    /// `fixed`, the static values of the entry `entry` at `bindings`, with
    /// `implementation`'s arithmetic parameters at the choice of the unit
    /// of `prerequisite`'s case ([`Tuner::following`]). A demand walk
    /// propagates the dependant's invocation demand onto `prerequisite` so
    /// its arithmetic parameters are tuned even when only the dependant runs
    /// (e.g. `routed_gate_up_part` on fully-streamed models). A listing
    /// leaves them free.
    fn following<P: EntryTuning>(
        &mut self,
        prerequisite: &P,
        (entry, bindings): (&'static str, &str),
        implementation: &NativeImplementation,
        fixed: NativeSpecialization,
        dependant_launches: usize,
    ) -> Result<NativeSpecialization, CatalogFailure> {
        match self {
            Self::Tuner(tuner) => {
                let key = unit_of(tuner.device().properties(), &tuner.model(), prerequisite)?;
                tuner
                    .following(&key, implementation, fixed)
                    .map_err(|outcome| failure(entry, bindings, outcome))
            }
            Self::Demand { model, target, .. } => {
                let key = unit_of(&target.properties(), model, prerequisite)?;
                self.record_demand(
                    prerequisite,
                    (key.0, key.1, key.2.statics),
                    dependant_launches,
                );
                Ok(fixed)
            }
            Self::Listing(_) | Self::ServedRanges { .. } => Ok(fixed),
        }
    }

    pub fn device(&self) -> Option<Device> {
        match self {
            Self::Tuner(tuner) => Some(tuner.device()),
            Self::Demand { target, .. } => target.device(),
            Self::Listing(_) | Self::ServedRanges { .. } => None,
        }
    }

    pub fn model(&self) -> ModelInputs<'a> {
        match self {
            Self::Tuner(tuner) => tuner.model(),
            Self::Listing(model) | Self::ServedRanges { model, .. } | Self::Demand { model, .. } => *model,
        }
    }

    pub fn into_tuner(self) -> Box<Tuner<'a>> {
        match self {
            Self::Tuner(tuner) => tuner,
            Self::Listing(_) | Self::ServedRanges { .. } | Self::Demand { .. } => {
                panic!("a metadata walk has no tuner")
            }
        }
    }
}

/// Prepare program entry `entry` at `specialization` on `device`: every
/// kernel the prepared programs hold is formed here. A program entry
/// publishes its results as tensors, so a prepared one holds no device
/// storage of its own (scalar-result slots) and the programs hold only their
/// owner (`AttestedPrograms::DEVICE_BYTES`).
pub(super) fn prepare_program<E: Entry>(
    device: &Device,
    entry: BoundEntry<E>,
    specialization: &NativeSpecialization,
) -> Result<NativeKernel<E>, seismic::LoadError> {
    const {
        assert!(
            E::NATIVE_SCALAR_RESULT_BYTES == 0,
            "a program entry has no scalar results"
        )
    };
    entry.prepare(device, specialization)
}

fn failure(entry: &'static str, bindings: &str, outcome: String) -> CatalogFailure {
    CatalogFailure::Preparation {
        entry,
        bindings: bindings.to_owned(),
        outcome,
    }
}

/// The static values of `implementation`, which must lie in the kernel's
/// domain (some configuration admits them) or the model cannot run on this
/// backend. `values` supplies this model's value of every dimension the call
/// site can fix; each dimension the implementation declares static must be
/// among them, and a declared parameter among them is fixed at its value.
fn domain_statics_with_cache(
    implementation: &seismic::OnDevice,
    entry: &'static str,
    elements: &[(&'static str, seismic::Element)],
    bindings: &str,
    values: &[(&str, u64)],
    admitted: Option<&std::cell::RefCell<std::collections::HashSet<PreparedKey>>>,
) -> Result<NativeSpecialization, CatalogFailure> {
    let mut specialization = NativeSpecialization::new();
    for name in &implementation.statics {
        let value = values
            .iter()
            .find(|(candidate, _)| candidate == name)
            .map(|(_, value)| *value)
            .ok_or_else(|| {
                failure(
                    entry,
                    bindings,
                    format!(
                        "the implementation declares `{name}` static, but the engine supplies no value for it"
                    ),
                )
            })?;
        specialization = specialization.with_static(name.clone(), value);
    }
    // A value the engine fixes for a declared parameter (one only a single
    // value of applies at these bindings) holds it at that value.
    for (name, value) in values {
        if implementation.params.iter().any(|parameter| parameter.name == *name) {
            specialization = specialization.with_param(*name, *value);
        }
    }
    if let Some(cache) = admitted {
        let key = (entry, elements.to_vec(), specialization.clone());
        if cache.borrow().contains(&key) {
            return Ok(specialization);
        }
        match implementation.admits(&specialization) {
            Ok(()) => {
                cache.borrow_mut().insert(key);
                return Ok(specialization);
            }
            Err(NativeSpecializationError::Inadmissible) => {
                return Err(CatalogFailure::KernelDomain {
                    entry,
                    elements: elements
                        .iter()
                        .map(|(name, element)| ((*name).to_owned(), element.name().to_owned()))
                        .collect(),
                    statics: specialization
                        .statics()
                        .iter()
                        .map(|(name, value)| (name.clone(), *value))
                        .collect(),
                });
            }
            Err(error) => return Err(failure(entry, bindings, error.to_string())),
        }
    }
    match implementation.admits(&specialization) {
        Ok(()) => Ok(specialization),
        Err(NativeSpecializationError::Inadmissible) => Err(CatalogFailure::KernelDomain {
            entry,
            elements: elements
                .iter()
                .map(|(name, element)| ((*name).to_owned(), element.name().to_owned()))
                .collect(),
            statics: specialization
                .statics()
                .iter()
                .map(|(name, value)| (name.clone(), *value))
                .collect(),
        }),
        Err(error) => Err(failure(entry, bindings, error.to_string())),
    }
}

fn domain_statics(
    implementation: &seismic::OnDevice,
    entry: &'static str,
    elements: &[(&'static str, seismic::Element)],
    bindings: &str,
    values: &[(&str, u64)],
) -> Result<NativeSpecialization, CatalogFailure> {
    domain_statics_with_cache(implementation, entry, elements, bindings, values, None)
}

/// [`domain_statics`] of `entry` on `backend`, at the element bindings it
/// prepares (its `where` may read them): a call site that drives several
/// entries from one set of `values` gives each only what it declares.
pub(crate) fn entry_statics<E: Entry>(
    backend: BackendName,
    entry: &BoundEntry<E>,
    bindings: &str,
    values: &[(&str, u64)],
) -> Result<NativeSpecialization, CatalogFailure> {
    let implementation =
        seismic::generated::native_implementation_at::<E>(backend, entry.elements())
            .map_err(|error| failure(E::NAME, bindings, error.to_string()))?
            .ok_or_else(|| failure(E::NAME, bindings, "native implementation absent".into()))?
            .at_device(&seismic::device::BackendFloor(backend));
    domain_statics(&implementation, E::NAME, entry.elements(), bindings, values)
}

impl<'a> Specializer<'a> {
    fn with_mode(backend: BackendName, tensor_operations: bool, mode: Mode<'a>) -> Self {
        Self {
            backend,
            tensor_operations,
            mode,
            implementations: std::cell::RefCell::new(std::collections::HashMap::new()),
            admitted_statics: std::cell::RefCell::new(std::collections::HashSet::new()),
            prepared: std::collections::HashMap::new(),
        }
    }

    pub fn new(device: &'a Device) -> Self {
        Self::with_mode(
            device.backend(),
            device.forms_tensor_operations(),
            Mode::Prepare(device),
        )
    }

    /// A specializer that collects every unique `(entry, elements,
    /// specialization)` formation across a serving walk without compiling any
    /// program yet, so they can be formed in parallel on `Workers`.
    pub fn collect(device: &'a Device) -> Self {
        Self::with_mode(
            device.backend(),
            device.forms_tensor_operations(),
            Mode::Collect(device, PlannedFormations::default()),
        )
    }

    /// Finish a `Mode::Collect` walk and extract its deduplicated formation
    /// closures along with the warmed implementation/admission caches.
    pub fn into_collected(self) -> CollectedSpecializer<'a> {
        let Mode::Collect(device, planned) = self.mode else {
            panic!("only a collecting specializer produces planned formations")
        };
        CollectedSpecializer {
            device,
            backend: self.backend,
            tensor_operations: self.tensor_operations,
            implementations: self.implementations,
            admitted_statics: self.admitted_statics,
            formations: planned.formations,
        }
    }

    /// A specializer for a tuning count or census of `device`'s programs,
    /// which forms nothing.
    pub fn count(device: &Device) -> Self {
        Self::with_mode(
            device.backend(),
            device.forms_tensor_operations(),
            Mode::Count(*device.properties()),
        )
    }

    /// A counting specializer against explicit device properties and tensor-op
    /// availability (for offline demand walks).
    #[cfg(test)]
    pub(super) fn count_properties(
        properties: seismic::device::DeviceProperties,
        tensor_operations: bool,
    ) -> Self {
        Self::with_mode(
            properties.backend(),
            tensor_operations,
            Mode::Count(properties),
        )
    }

    /// A specializer for a search's count of `device`'s programs: it forms
    /// nothing, and collects every entry without tuning parameters
    /// ([`Specializer::into_untuned`]) but those of `formed`, which an
    /// earlier round of the search formed ([`UntunedEntries::formed`]).
    pub fn count_untuned(
        device: &'a Device,
        formed: std::collections::HashSet<KernelRequest>,
    ) -> Self {
        Self::with_mode(
            device.backend(),
            device.forms_tensor_operations(),
            Mode::CountUntuned(
                device,
                UntunedEntries {
                    requests: formed,
                    formations: Vec::new(),
                },
            ),
        )
    }

    /// The entries without tuning parameters a search's count collected.
    pub fn into_untuned(self) -> UntunedEntries<'a> {
        match self.mode {
            Mode::CountUntuned(_, untuned) => untuned,
            Mode::Prepare(_) | Mode::Collect(..) | Mode::Count(_) | Mode::List(_) => {
                panic!("only a search's count collects untuned entries")
            }
        }
    }

    /// A specializer that lists the request of every entry, without a
    /// device: those of a device with every optional form, so the listing
    /// covers any device of the backend.
    pub fn list(backend: BackendName) -> Self {
        Self::with_mode(
            backend,
            backend == BackendName::Metal,
            Mode::List(Vec::new()),
        )
    }

    pub fn backend(&self) -> BackendName {
        self.backend
    }

    pub fn forms_tensor_operations(&self) -> bool {
        self.tensor_operations
    }

    /// The requests a listing named, in walk order.
    pub fn into_requests(self) -> Vec<KernelRequest> {
        match self.mode {
            Mode::List(requests) => requests,
            Mode::Prepare(_) | Mode::Collect(..) | Mode::Count(_) | Mode::CountUntuned(..) => {
                panic!("only a listing names requests")
            }
        }
    }

    /// `entry`'s implementation at its element bindings, bound to the target
    /// device's properties (or the backend floor during device-less listing),
    /// whose configurations its preparation forms.
    fn implementation<E: Entry>(
        &self,
        entry: &BoundEntry<E>,
        bindings: &str,
    ) -> Result<std::rc::Rc<seismic::OnDevice>, CatalogFailure> {
        let key = (E::NAME, entry.elements().to_vec());
        if let Some(cached) = self.implementations.borrow().get(&key) {
            return Ok(std::rc::Rc::clone(cached));
        }
        let implementation =
            seismic::generated::native_implementation_at::<E>(self.backend, entry.elements())
                .map_err(|error| failure(E::NAME, bindings, error.to_string()))?
                .unwrap_or_else(|| {
                    panic!(
                        "`{}` has no {} implementation, which the kernels crate's build rules out",
                        E::NAME,
                        self.backend.as_str()
                    )
                });
        let bound = std::rc::Rc::new(match &self.mode {
            Mode::Prepare(device) | Mode::Collect(device, _) | Mode::CountUntuned(device, _) => {
                implementation.at_device(device.properties())
            }
            Mode::Count(properties) => implementation.at_device(properties),
            Mode::List(_) => implementation
                .at_device(&seismic::device::BackendFloor(self.backend)),
        });
        self.implementations
            .borrow_mut()
            .insert(key, std::rc::Rc::clone(&bound));
        Ok(bound)
    }

    /// Validate and build `domain_statics` using this specializer's per-walk
    /// admission cache.
    pub(super) fn fixed_specialization<E: seismic::Untuned>(
        &self,
        bindings: &str,
        values: &[(&str, u64)],
        entry: &BoundEntry<E>,
    ) -> Result<NativeSpecialization, CatalogFailure> {
        let implementation = self.implementation(entry, bindings)?;
        domain_statics_with_cache(
            &implementation,
            E::NAME,
            entry.elements(),
            bindings,
            values,
            Some(&self.admitted_statics),
        )
    }

    /// Prepare `entry` at `specialization`, record it for a search's count
    /// when it has no tuning unit of its own (`!tuned`), or list it.
    fn form<E: Entry>(
        &mut self,
        entry: BoundEntry<E>,
        bindings: &str,
        specialization: &NativeSpecialization,
        tuned: bool,
    ) -> Result<Option<NativeKernel<E>>, CatalogFailure> {
        match &mut self.mode {
            Mode::Prepare(device) => {
                let key = (E::NAME, entry.elements().to_vec(), specialization.clone());
                if let Some(cached) = self.prepared.get(&key) {
                    let kernel = cached
                        .downcast_ref::<NativeKernel<E>>()
                        .expect("prepared kernel cache entry matches entry type");
                    return Ok(Some(kernel.clone()));
                }
                let kernel = prepare_program(device, entry, specialization)
                    .map_err(|error| failure(E::NAME, bindings, error.to_string()))?;
                self.prepared.insert(key, Box::new(kernel.clone()));
                Ok(Some(kernel))
            }
            Mode::Collect(device, planned) => {
                planned.add(*device, entry, bindings, specialization);
                Ok(None)
            }
            Mode::Count(_) => Ok(None),
            Mode::CountUntuned(device, untuned) => {
                if !tuned {
                    untuned.add(*device, entry, bindings, specialization.clone());
                }
                Ok(None)
            }
            Mode::List(requests) => {
                requests.push(entry.request(self.backend, specialization));
                Ok(None)
            }
        }
    }

    /// Prepare an entry without tuning parameters on any backend
    /// ([`seismic::Untuned`]); `None` during a count or a listing.
    pub fn fixed<E: seismic::Untuned>(
        &mut self,
        bindings: &str,
        values: &[(&str, u64)],
        entry: BoundEntry<E>,
    ) -> Result<Option<NativeKernel<E>>, CatalogFailure> {
        let specialization = self.fixed_specialization(bindings, values, &entry)?;
        self.form(entry, bindings, &specialization, false)
    }

    /// Prepare an entry at its declared defaults, resolving any device-derived
    /// parameter defaults on the opened device; `None` during a count or a
    /// listing.
    pub fn at_defaults<E: Entry>(
        &mut self,
        bindings: &str,
        values: &[(&str, u64)],
        entry: BoundEntry<E>,
    ) -> Result<Option<NativeKernel<E>>, CatalogFailure> {
        let implementation = self.implementation(&entry, bindings)?;
        let statics = domain_statics_with_cache(
            &implementation,
            E::NAME,
            entry.elements(),
            bindings,
            values,
            Some(&self.admitted_statics),
        )?;
        let specialization = match &self.mode {
            Mode::Prepare(_) | Mode::Collect(..) | Mode::CountUntuned(..) => implementation
                .default_specialization(&statics)
                .map_err(|error| failure(E::NAME, bindings, error.to_string()))?,
            Mode::Count(_) | Mode::List(_) => statics,
        };
        self.form(entry, bindings, &specialization, false)
    }

    /// Prepare an entry through its tuning case: static values from the
    /// case, parameters tuned on the device when the implementation declares
    /// any. `None` during a tuning count, which forms nothing, or a listing,
    /// which tunes nothing.
    pub fn tuned<T: EntryTuning>(
        &mut self,
        tuning: &mut Tuning<'_>,
        case: &T,
    ) -> Result<Option<NativeKernel<T::Entry>>, CatalogFailure> {
        let (specialization, has_params) = self.specialization(tuning, case)?;
        self.form(case.entry(), &case.bindings(), &specialization, has_params)
    }

    /// The specialization [`Self::tuned`] prepares `case`'s entry at, and
    /// whether the implementation declares tuning parameters on this device.
    fn specialization<T: EntryTuning>(
        &mut self,
        tuning: &mut Tuning<'_>,
        case: &T,
    ) -> Result<(NativeSpecialization, bool), CatalogFailure> {
        let implementation = self.implementation(&case.entry(), &case.bindings())?;
        let has_params = implementation.implementation().has_tuning_parameters();
        let fixed = self.case_statics(&tuning.model(), case, &implementation)?;
        let specialization = self.chosen(tuning, case, implementation.implementation(), fixed)?;
        Ok((specialization, has_params))
    }

    fn record_served_range<T: EntryTuning>(
        &self,
        model: &ModelInputs<'_>,
        served_rows: &mut std::collections::HashMap<super::tuning::DemandKey, Range<u64>>,
        served: Range<u64>,
        case: &T,
    ) -> Result<(), CatalogFailure> {
        let implementation = self.implementation(&case.entry(), &case.bindings())?;
        if !implementation.implementation().has_tuning_parameters() {
            return Ok(());
        }
        let statics = self.case_statics(model, case, &implementation)?;
        let base_key = (
            <T::Entry as Entry>::NAME,
            case.bindings(),
            statics.statics().clone(),
        );
        served_rows
            .entry(base_key)
            .and_modify(|existing| *existing = union_range(existing.clone(), served.clone()))
            .or_insert(served);
        Ok(())
    }

    /// [`Self::tuned`] of `case` at each range of the rows `served` that it
    /// is tuned by ([`Self::partition`]), each range a unit of its own
    /// ([`Ranged`]), and the kernels bound by rows, one for each run of
    /// neighbouring ranges tuned to one choice ([`Self::by_range`]). `None`
    /// as `tuned` is.
    pub fn tuned_ranges<T: EntryTuning>(
        &mut self,
        tuning: &mut Tuning<'_>,
        served: Range<u64>,
        case: T,
    ) -> Result<Option<RangedKernels<T::Entry>>, CatalogFailure> {
        if let Tuning::ServedRanges { model, served_rows } = tuning {
            self.record_served_range(model, served_rows, served, &case)?;
            return Ok(None);
        }
        let ranges = self.partition(tuning, served, &case)?;
        self.by_range(&case, ranges, |this, unit| this.specialization(&mut *tuning, unit))
    }

    /// [`Self::tuned_following`] of `case` at each range of
    /// `prerequisite`'s partition of `served` ([`Self::tuned_ranges`]): each
    /// range follows the unit of `prerequisite`'s same range, so its kernel
    /// keeps the bits of the prerequisite's kernel at those rows. An
    /// implementation without tuning parameters has nothing to follow and
    /// one specialization at every row.
    pub fn tuned_ranges_following<T: EntryTuning, P: EntryTuning>(
        &mut self,
        tuning: &mut Tuning<'_>,
        served: Range<u64>,
        case: T,
        prerequisite: P,
    ) -> Result<Option<RangedKernels<T::Entry>>, CatalogFailure> {
        if let Tuning::ServedRanges { model, served_rows } = tuning {
            self.record_served_range(model, served_rows, served.clone(), &case)?;
            self.record_served_range(model, served_rows, served, &prerequisite)?;
            return Ok(None);
        }
        if !self
            .implementation(&case.entry(), &case.bindings())?
            .implementation()
            .has_tuning_parameters()
        {
            return self.tuned_ranges(tuning, served, case);
        }
        let ranges = self.partition(tuning, served, &prerequisite)?;
        self.by_range(&case, ranges, |this, unit| {
            this.specialization_following(
                &mut *tuning,
                unit,
                &Ranged::new(prerequisite.clone(), unit.rows().clone()),
            )
        })
    }

    /// The ranges `case` is tuned at over `served`: `served` cut where its
    /// declaration says its choice can differ by its rows between the
    /// case's points, and between every two of them on a backend where a
    /// unit forms no program ([`row_cuts`], at the case's statics), each
    /// range holding points of the case's own ([`row_ranges`]). An implementation
    /// without tuning parameters has one specialization at every row: its
    /// partition is the one range `served`.
    fn partition<T: EntryTuning>(
        &self,
        tuning: &Tuning<'_>,
        served: Range<u64>,
        case: &T,
    ) -> Result<Vec<Range<u64>>, CatalogFailure> {
        let implementation = self.implementation(&case.entry(), &case.bindings())?;
        if !implementation.implementation().has_tuning_parameters() {
            return Ok(vec![served]);
        }
        let model = tuning.model();
        let statics = self.case_statics(&model, case, &implementation)?;
        let base_key = (
            <T::Entry as Entry>::NAME,
            case.bindings(),
            statics.statics().clone(),
        );
        let effective = tuning.effective_served(&base_key, served.clone());
        let points = case
            .points(model.limits)
            .into_iter()
            .map(|point| point.rows)
            .collect::<Vec<_>>();
        let served = if points.iter().any(|point| effective.contains(point)) {
            effective
        } else {
            served
        };
        let mut cuts = row_cuts(
            &implementation,
            &statics,
            case.row_dimension(),
            &served,
            &points,
        );
        cuts.extend_from_slice(case.row_regime_cuts());
        Ok(row_ranges(served, &cuts, &points))
    }

    /// `case`'s kernels at the specialization `choose` gives its unit of
    /// each of `ranges` (a partition, ascending), bound by rows. Each range
    /// is a unit with a choice of its own; neighbouring ranges of one
    /// choice are one kernel's, prepared once and serving the rows of them
    /// all, so the kernels are the entry's distinct choices by its rows
    /// and nothing is prepared twice.
    fn by_range<T: EntryTuning>(
        &mut self,
        case: &T,
        ranges: Vec<Range<u64>>,
        mut choose: impl FnMut(&mut Self, &Ranged<T>) -> Result<(NativeSpecialization, bool), CatalogFailure>,
    ) -> Result<Option<RangedKernels<T::Entry>>, CatalogFailure> {
        let mut choices: Vec<(Range<u64>, String, NativeSpecialization, bool)> = Vec::new();
        for rows in ranges {
            let unit = Ranged::new(case.clone(), rows.clone());
            let (specialization, has_params) = choose(&mut *self, &unit)?;
            match choices.last_mut() {
                Some((served, _, last, _)) if *last == specialization => served.end = rows.end,
                _ => choices.push((rows, unit.bindings(), specialization, has_params)),
            }
        }
        let mut parts = Vec::with_capacity(choices.len());
        for (rows, bindings, specialization, has_params) in choices {
            parts.push(
                self.form(case.entry(), &bindings, &specialization, has_params)?
                    .map(|kernel| (rows, kernel)),
            );
        }
        Ok(parts
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .map(RangedKernels::new))
    }

    /// Prepare an entry through its tuning case as [`Self::tuned`] does, a
    /// dependant of the unit of `prerequisite`'s case: its arithmetic
    /// parameters are at that unit's choice ([`Tuner::following`]), so its
    /// results carry the prerequisite's bits, and it is tuned in the others.
    pub fn tuned_following<T: EntryTuning, P: EntryTuning>(
        &mut self,
        tuning: &mut Tuning<'_>,
        case: &T,
        prerequisite: &P,
    ) -> Result<Option<NativeKernel<T::Entry>>, CatalogFailure> {
        let (specialization, has_params) = self.specialization_following(tuning, case, prerequisite)?;
        self.form(case.entry(), &case.bindings(), &specialization, has_params)
    }

    /// The specialization [`Self::tuned_following`] prepares `case`'s entry
    /// at, and whether the implementation declares tuning parameters on this
    /// device.
    fn specialization_following<T: EntryTuning, P: EntryTuning>(
        &mut self,
        tuning: &mut Tuning<'_>,
        case: &T,
        prerequisite: &P,
    ) -> Result<(NativeSpecialization, bool), CatalogFailure> {
        let bindings = case.bindings();
        let implementation = self.implementation(&case.entry(), &bindings)?;
        if !implementation.implementation().has_tuning_parameters() {
            return self.specialization(tuning, case);
        }
        let fixed = self.case_statics(&tuning.model(), case, &implementation)?;
        let fixed = tuning.following(
            prerequisite,
            (<T::Entry as Entry>::NAME, &bindings),
            implementation.implementation(),
            fixed,
            case.launches(),
        )?;
        let specialization = self.chosen(tuning, case, implementation.implementation(), fixed)?;
        Ok((specialization, true))
    }

    /// The specialization `case`'s entry is prepared at from `fixed`: tuned
    /// in its free parameters by a tuner, `fixed` in any other walk.
    fn chosen<T: EntryTuning>(
        &mut self,
        tuning: &mut Tuning<'_>,
        case: &T,
        implementation: &NativeImplementation,
        fixed: NativeSpecialization,
    ) -> Result<NativeSpecialization, CatalogFailure> {
        let entry = <T::Entry as Entry>::NAME;
        let bindings = case.bindings();
        Ok(match tuning {
            Tuning::Tuner(tuner) if implementation.has_tuning_parameters() => {
                tuner.tune(case, implementation, &fixed)?
            }
            Tuning::Demand { .. } => {
                tuning.record_demand(
                    case,
                    (entry, bindings, fixed.statics().clone()),
                    case.launches(),
                );
                fixed
            }
            Tuning::Tuner(_) | Tuning::Listing(_) | Tuning::ServedRanges { .. } => fixed,
        })
    }
    fn case_statics<T: EntryTuning>(
        &self,
        model: &ModelInputs<'_>,
        case: &T,
        implementation: &seismic::OnDevice,
    ) -> Result<NativeSpecialization, CatalogFailure> {
        let entry = <T::Entry as Entry>::NAME;
        let bindings = case.bindings();
        let values = case
            .statics(model)
            .map_err(|outcome| failure(entry, &bindings, outcome))?;
        domain_statics_with_cache(
            implementation,
            entry,
            case.entry().elements(),
            &bindings,
            &values,
            Some(&self.admitted_statics),
        )
    }
}

/// The static values `case` fixes `implementation` at for `model`.
fn case_statics<T: EntryTuning>(
    model: &ModelInputs<'_>,
    case: &T,
    implementation: &seismic::OnDevice,
) -> Result<NativeSpecialization, CatalogFailure> {
    let entry = <T::Entry as Entry>::NAME;
    let bindings = case.bindings();
    let values = case
        .statics(model)
        .map_err(|outcome| failure(entry, &bindings, outcome))?;
    domain_statics(implementation, entry, case.entry().elements(), &bindings, &values)
}

/// The unit of `case` on a device with `properties` for `model`.
fn unit_of<T: EntryTuning>(
    properties: &seismic::device::DeviceProperties,
    model: &ModelInputs<'_>,
    case: &T,
) -> Result<super::tuning::TuningKey, CatalogFailure> {
    let entry = <T::Entry as Entry>::NAME;
    let bindings = case.bindings();
    let implementation = seismic::generated::native_implementation_at::<T::Entry>(
        properties.backend(),
        case.entry().elements(),
    )
    .map_err(|error| failure(entry, &bindings, error.to_string()))?
    .ok_or_else(|| failure(entry, &bindings, "native implementation absent".into()))?
    .at_device(properties);
    let fixed = case_statics(model, case, &implementation)?;
    Ok(super::tuning::unit_key(entry, bindings, &fixed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnitude_kernels::{
        routed_down, routed_down_project, routed_gate_up, routed_gate_up_part, routed_output,
        routed_output_project, routed_output_streamed, routed_route_shared, routed_route_streamed, routed_select,
        routed_select_streamed, routed_up, routed_up_part,
    };
    use seismic::BackendName;

    /// A streamed layer's route, selection, gate/up passes and sited
    /// projections follow their resident entry: on every backend that declares both, a dependant is fixed at
    /// exactly its arithmetic parameters, each at the resident choice's
    /// value, which the resident declares arithmetic over the same values;
    /// each other parameter, its launch shape, is left to its search with
    /// every value it declares.
    #[test]
    fn a_streamed_route_follows_its_residents_arithmetic_and_searches_its_launch() {
        fn follows<R: Entry, S: Entry>(backend: BackendName) {
            let Some(resident) =
                seismic::generated::native_implementation_for_backend::<R>(backend).unwrap()
            else {
                return;
            };
            let streamed = seismic::generated::native_implementation_for_backend::<S>(backend)
                .unwrap()
                .unwrap();
            if !streamed.has_tuning_parameters() {
                assert!(
                    !resident.has_tuning_parameters(),
                    "{} on {backend:?} has parameters that {} does not follow",
                    R::NAME,
                    S::NAME
                );
                return;
            }
            // A resident choice away from every default.
            let choice = resident
                .params
                .iter()
                .fold(NativeSpecialization::new(), |choice, parameter| {
                    choice.with_param(parameter.name.clone(), *parameter.values.last().unwrap())
                });
            let fixed = super::super::tuning::arithmetic_of(&streamed, &choice).unwrap();
            let searched = streamed
                .params
                .iter()
                .filter(|parameter| !fixed.iter().any(|(name, _)| *name == parameter.name))
                .collect::<Vec<_>>();
            assert!(
                !searched.is_empty(),
                "{} on {backend:?} has no launch shape to search",
                S::NAME
            );
            for parameter in searched {
                assert!(parameter.values.len() > 1, "{parameter:?}");
            }
            for (name, value) in fixed {
                let own = resident.params.iter().find(|parameter| parameter.name == name).unwrap();
                let followed = streamed.params.iter().find(|parameter| parameter.name == name).unwrap();
                assert!(own.arithmetic && own.values == followed.values, "{name} on {backend:?}");
                assert_eq!(choice.param(&name), Some(value));
            }
        }
        for backend in [BackendName::Metal, BackendName::Cuda, BackendName::Vulkan] {
            follows::<routed_route_shared::Entry, routed_route_streamed::Entry>(backend);
            follows::<routed_select::Entry, routed_select_streamed::Entry>(backend);
            follows::<routed_gate_up::Entry, routed_gate_up_part::Entry>(backend);
            follows::<routed_up::Entry, routed_up_part::Entry>(backend);
            follows::<routed_output::Entry, routed_output_project::Entry>(backend);
            if matches!(backend, BackendName::Cuda) {
                follows::<routed_output::Entry, routed_output_streamed::Entry>(backend);
            }
            follows::<routed_down::Entry, routed_down_project::Entry>(backend);
        }
    }

    /// The load's twin of graph construction's domain check: routed choices
    /// exceeding the Metal kernel's simdgroup-per-threadgroup limit
    /// (`K + SHARED <= device.max_group_threads / device.subgroup_width`) are
    /// refused before any tuning, naming the call's statics.
    #[test]
    fn statics_outside_the_kernel_domain_are_refused() {
        use seismic_lang::device::DeviceValues;

        let bf16 = seismic::Element::bf16();
        let bound_elements = [("A", bf16), ("EDW", bf16), ("SDW", bf16), ("NW", bf16)];
        let check = |implementation: &seismic::OnDevice, props: &dyn DeviceValues| {
            // With `S = 256` (`SHARED = 1`), `K = max_simdgroups` gives
            // `K + SHARED = max_simdgroups + 1`, violating `routed.seismic`'s
            // Metal `summed` domain `K + SHARED <= max_group_threads / subgroup_width`.
            let max_simdgroups = props.value("max_group_threads") / props.value("subgroup_width");
            let values = [
                ("H", 256),
                ("SN", 1),
                ("IN", 0),
                ("K", max_simdgroups),
                ("F", 512),
                ("S", 256),
                ("DS", 0),
                ("DR", 0),
                ("SDS", 0),
                ("RHT", 0),
                ("SRHT", 0),
            ];
            let outcome = domain_statics(
                implementation,
                "routed_output",
                &bound_elements,
                "A=bf16,EDW=bf16,SDW=bf16,NW=bf16",
                &values,
            );
            let Err(CatalogFailure::KernelDomain {
                entry,
                elements,
                statics,
            }) = outcome
            else {
                panic!(
                    "expected KernelDomain refusal for out-of-domain statics (K={max_simdgroups}, S=256), got {outcome:?}"
                );
            };
            assert_eq!(entry, "routed_output");
            assert_eq!(
                elements,
                bound_elements
                    .iter()
                    .map(|(name, element)| ((*name).to_owned(), element.name().to_owned()))
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                statics,
                [
                    ("DR", 0),
                    ("DS", 0),
                    ("F", 512),
                    ("H", 256),
                    ("IN", 0),
                    ("K", max_simdgroups),
                    ("RHT", 0),
                    ("S", 256),
                    ("SDS", 0),
                    ("SN", 1),
                    ("SRHT", 0),
                ]
                .map(|(name, value)| (name.to_owned(), value))
                .to_vec()
            );
            assert!(
                domain_statics(
                    implementation,
                    "routed_output",
                    &bound_elements,
                    "A=bf16,EDW=bf16,SDW=bf16,NW=bf16",
                    &[
                        ("H", 256),
                        ("SN", 1),
                        ("IN", 0),
                        ("K", 2),
                        ("F", 512),
                        ("S", 256),
                        ("DS", 0),
                        ("DR", 0),
                        ("SDS", 0),
                        ("RHT", 0),
                        ("SRHT", 0),
                    ],
                )
                .is_ok()
            );
        };

        // Always verify against the Metal backend floor so non-Metal hosts catch
        // kernel-domain drift too.
        let floor = seismic::device::BackendFloor(BackendName::Metal);
        let floor_impl = seismic::generated::native_implementation_at::<routed_output::Entry>(
            BackendName::Metal,
            &bound_elements,
        )
        .unwrap()
        .unwrap()
        .at_device(&floor);
        check(&floor_impl, &floor);

        // And when a live Metal device is available, verify against its real properties.
        let catalog = seismic::Devices::discover(&[]).unwrap();
        if crate::test_support::available(&catalog, BackendName::Metal) {
            let device = crate::test_support::open_backend(&catalog, BackendName::Metal)
                .expect("an available Metal executor opens");
            let implementation = seismic::generated::native_implementation_at::<routed_output::Entry>(
                BackendName::Metal,
                &bound_elements,
            )
            .unwrap()
            .unwrap()
            .at_device(device.properties());
            check(&implementation, device.properties());
        }
    }

    /// Preparation's `domain_statics`, `default_specialization`, and `row_cuts`
    /// must bind device properties before evaluating any `where` clause or
    /// default expression: `attention_prefill` (including the W=512 BF16
    /// M=1..9 shape), `dense_output`, `routed_expand`, `stream_mix_sinkhorn`,
    /// and `sample_rows` must succeed with zero `Unbound("device.*")` errors
    /// on both CUDA and Metal.
    #[test]
    fn device_dependent_entries_pass_domain_statics_and_row_cuts_with_zero_unbound_errors() {
        use magnitude_kernels::{
            attention_prefill, dense_output, routed_expand, sample_rows, stream_mix_sinkhorn,
        };
        use seismic::Element;

        let bf16 = Element::bf16();
        let prefill_values = [
            ("KV", 8),
            ("G", 4),
            ("P", 256),
            ("S", 0),
            ("I", 0),
            ("U", 0),
            ("F", 1),
            ("NQ", 1),
            ("N", 1),
            ("NV", 0),
            ("B", 0),
            ("BR", 1),
            ("SK", 0),
            ("RA", 0),
            ("RT", 0),
            ("RO", 0),
            ("VK", 0),
            ("KR", 0),
            ("AB", 0),
            ("KS", 0),
        ];

        for backend in [BackendName::Cuda, BackendName::Metal] {
            let floor = seismic::device::BackendFloor(backend);

            // 1. attention_prefill with W=2*P+S=512, A=bf16, M=1..9
            let prefill_impl = seismic::generated::native_implementation_at::<
                attention_prefill::Entry,
            >(backend, &[("A", bf16)])
            .unwrap()
            .unwrap()
            .at_device(&floor);
            let prefill_statics = domain_statics(
                &prefill_impl,
                "attention_prefill",
                &[("A", bf16)],
                "A=bf16,M=1..9",
                &prefill_values,
            )
            .unwrap_or_else(|e| panic!("attention_prefill domain_statics on {backend:?}: {e:?}"));
            prefill_impl
                .default_specialization(&prefill_statics)
                .unwrap_or_else(|e| {
                    panic!("attention_prefill default_specialization on {backend:?}: {e:?}")
                });
            let _ = row_cuts(
                &prefill_impl,
                &prefill_statics,
                "M",
                &(1..10),
                &[1, 2, 4, 8],
            );

            // 2. dense_output
            let dense_impl = seismic::generated::native_implementation_at::<dense_output::Entry>(
                backend,
                &[("A", bf16), ("DW", bf16)],
            )
            .unwrap()
            .unwrap()
            .at_device(&floor);
            let dense_statics = domain_statics(
                &dense_impl,
                "dense_output",
                &[("A", bf16), ("DW", bf16)],
                "A=bf16,DW=bf16",
                &[("H", 2048), ("SN", 1), ("IN", 0), ("F", 5632), ("DS", 0), ("DB", 0)],
            )
            .unwrap_or_else(|e| panic!("dense_output domain_statics on {backend:?}: {e:?}"));
            dense_impl
                .default_specialization(&dense_statics)
                .unwrap_or_else(|e| {
                    panic!("dense_output default_specialization on {backend:?}: {e:?}")
                });

            // 3. routed_expand
            let routed_impl = seismic::generated::native_implementation_at::<routed_expand::Entry>(
                backend,
                &[("A", bf16), ("EGW", bf16), ("EUW", bf16), ("SGW", bf16), ("SUW", bf16)],
            )
            .unwrap()
            .unwrap()
            .at_device(&floor);
            let routed_statics = domain_statics(
                &routed_impl,
                "routed_expand",
                &[("A", bf16), ("EGW", bf16), ("EUW", bf16), ("SGW", bf16), ("SUW", bf16)],
                "A=bf16",
                &[
                    ("H", 2048),
                    ("E", 64),
                    ("K", 8),
                    ("F", 1536),
                    ("S", 0),
                    ("GS", 0),
                    ("GR", 0),
                    ("US", 0),
                    ("UR", 0),
                    ("SGS", 0),
                    ("SUS", 0),
                    ("RHT", 0),
                    ("SRHT", 0),
                ],
            )
            .unwrap_or_else(|e| panic!("routed_expand domain_statics on {backend:?}: {e:?}"));
            routed_impl
                .default_specialization(&routed_statics)
                .unwrap_or_else(|e| {
                    panic!("routed_expand default_specialization on {backend:?}: {e:?}")
                });

            // 4. stream_mix_sinkhorn
            let stream_impl =
                seismic::generated::native_implementation_at::<stream_mix_sinkhorn::Entry>(
                    backend,
                    &[],
                )
                .unwrap()
                .unwrap()
                .at_device(&floor);
            let stream_statics = domain_statics(
                &stream_impl,
                "stream_mix_sinkhorn",
                &[],
                "",
                &[("H", 2048), ("S", 4), ("P", 4)],
            )
            .unwrap_or_else(|e| panic!("stream_mix_sinkhorn domain_statics on {backend:?}: {e:?}"));
            stream_impl
                .default_specialization(&stream_statics)
                .unwrap_or_else(|e| {
                    panic!("stream_mix_sinkhorn default_specialization on {backend:?}: {e:?}")
                });

            // 5. sample_rows
            let sample_impl =
                seismic::generated::native_implementation_at::<sample_rows::Entry>(backend, &[])
                    .unwrap()
                    .unwrap()
                    .at_device(&floor);
            let sample_statics =
                domain_statics(&sample_impl, "sample_rows", &[], "", &[("V", 151_936)])
                    .unwrap_or_else(|e| panic!("sample_rows domain_statics on {backend:?}: {e:?}"));
            sample_impl
                .default_specialization(&sample_statics)
                .unwrap_or_else(|e| {
                    panic!("sample_rows default_specialization on {backend:?}: {e:?}")
                });
        }
    }

    #[test]
    fn collect_mode_deduplicates_formations_and_populates_prepare_cache() {
        use magnitude_kernels::import_dense;
        use seismic::Element;

        let device = seismic::Devices::discover(&[])
            .expect("discover devices")
            .open_backend(BackendName::Cpu)
            .expect("open CPU device");
        let entry = || {
            import_dense::native_entry_with(import_dense::Elements {
                E: Element::f32(),
                U: Element::f32(),
            })
        };

        let mut collector = Specializer::collect(&device);
        assert!(collector.fixed("f32->f32", &[], entry()).unwrap().is_none());
        // A duplicate request with identical `(entry, elements, specialization)`
        // must be deduplicated so parallel formation compiles each once.
        assert!(collector.fixed("f32->f32", &[], entry()).unwrap().is_none());

        let mut collected = collector.into_collected();
        let formations = collected.take_formations();
        assert_eq!(formations.len(), 1, "duplicate entry must be collected once");

        let workers = seismic::Workers::new(2);
        let slots: Vec<std::sync::Mutex<Option<PlannedFormation<'_>>>> = formations
            .into_iter()
            .map(|formation| std::sync::Mutex::new(Some(formation)))
            .collect();
        let outcomes = workers.each(&slots, |slot| {
            slot.lock().unwrap().take().unwrap()()
        });
        let mut prepared = PreparedKernelMap::new();
        for outcome in outcomes {
            let (key, kernel) = outcome.expect("CPU import_dense prepares on worker thread");
            prepared.insert(key, kernel);
        }
        assert_eq!(prepared.len(), 1);

        let mut spec = collected.into_prepare(prepared);
        let first = spec
            .fixed("f32->f32", &[], entry())
            .unwrap()
            .expect("prepared kernel served from pre-populated map");
        let second = spec
            .fixed("f32->f32", &[], entry())
            .unwrap()
            .expect("repeat call reuses cached kernel");
        drop((first, second));
    }
}
