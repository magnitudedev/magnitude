//! What moving a load's experts costs on this machine, beside what its
//! kernels cost ([`super::executor_costs`]) and where a miss is computed
//! ([`super::cost`]): the reads, landings and transfers the cost function
//! and the prompt-group model take from measurement.
//!
//! - **The model store's read line** ([`StorageCosts`]): a read of `b`
//!   bytes takes `λ + b / D`, measured by the job on a probe file of its
//!   own in the store, of no model: what assessment prices every streamed
//!   model's file reads by.
//! - **The served file's read line** is the drive's own
//!   (`seismic_io::Totals::line`), from a load's reads of its volumes; a
//!   load's demand reads are counted beside it ([`RequestReads`]).
//! - **The landing line** ([`FileLine`]): what a request's file misses add
//!   past their reads as the host lands them into a host tier (on unified
//!   memory the device's convert prices it, `cost::LandingLine`).
//! - **The convert's ceiling** ([`ConvertCosts`]), per bank group: a stored
//!   record's conversion into its resident form by a landing launch
//!   (`routed_land`, every routed tensor of each entry), from staging and
//!   into records both in the device's own memory, wherever a load lays
//!   them, every entry landed and its slot answered before the launch: the
//!   slope through launches of one record and of [`CONVERTED_RECORDS`].
//! - **The host memory's read line** ([`MemoryCosts`]), where a bank has a
//!   host tier (a record's read from it,
//!   [`magnitude_cost_model::HostLines::memory`]): reading `b` bytes of host
//!   memory with every CPU at once takes `b · ρ` past the readers' start,
//!   the slope through sweeps of none and of a span beyond the host's
//!   caches.
//!
//! The convert and host memory lines are points a load requests of the
//! measurement job (`PointRequest`), keyed by the executor and the form or
//! readers they depend on ([`PointKey`]); the job measures them
//! (`ConvertForm::measure`, `MemoryCosts::measure`) and a load reads them
//! from the records ([`ConvertCosts::stored`]), measuring
//! nothing: until they are stored, a load's decision runs its policy that
//! needs no cost. No figure is fitted: each is a line through measured
//! points (`seismic::measure::Sums::fit`), of no negative term by
//! construction ([`Terms`]), and a recorded line that breaks them is
//! refused as it is read.

use super::executor_costs::{executor_identity, failed, named, ExecutorCostsError, Formation, Walks};
use crate::operators::routed::streamed::land_launch;
use crate::planning::{BankBinding, ExpertBankPlan, RecordTensor, RecordTensors};
use magnitude_kernels::{constants, dense_output, routed_copy, routed_gate_up, routed_land};
use seismic::measure::{
    Gauge, InvalidLine, Pending, Reason, Record, RecordStore, StoreError, Sums, Terms, Timing, Unformed, Work,
};
use seismic::{
    Device, DeviceTopology, Element, Executor, GraphTiming, NativeKernel, Point,
    PointKey, Tensor,
};
use std::cell::OnceCell;
use std::fmt;
use std::path::Path;
use std::time::Instant;
use magnitude_cost_model::{ReadLine, RecordLine};

/// The served file's demand reads as a load's real work made them: each
/// its stored bytes and the seconds from a worker taking its first piece to
/// its last's end. Sums of a window are the difference of the sums at its
/// ends ([`Self::since`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RequestReads {
    pub requests: u64,
    pub bytes: f64,
    pub seconds: f64,
}

impl RequestReads {
    /// Count one request of `bytes` read in `seconds`.
    pub fn add(&mut self, bytes: u64, seconds: f64) {
        self.requests += 1;
        self.bytes += bytes as f64;
        self.seconds += seconds;
    }

    /// The reads of `self` and then `later`, of one served path.
    pub fn merge(&self, later: &Self) -> Self {
        Self { requests: self.requests + later.requests, bytes: self.bytes + later.bytes, seconds: self.seconds + later.seconds }
    }

    /// The reads counted after `earlier`.
    pub fn since(&self, earlier: &Self) -> Self {
        Self { requests: self.requests - earlier.requests, bytes: self.bytes - earlier.bytes, seconds: self.seconds - earlier.seconds }
    }
}

/// A host-timed submission, complete when submitted.
pub(super) struct Done(f64);

impl Pending<String> for Done {
    fn seconds(&self) -> Result<f64, String> {
        Ok(self.0)
    }
    fn wait(&self) -> Result<(), String> {
        Ok(())
    }
}

/// The records a convert ceiling's larger landing launch converts
/// ([`ConvertCosts`]): enough of a record's row tiles that the device is
/// full however few rows a record holds.
pub const CONVERTED_RECORDS: u64 = 64;

/// Why the convert's ceiling ([`ConvertCosts`]) could not be had; each
/// point is named by the records it converts.
#[derive(Clone, Debug, PartialEq)]
pub enum CeilingError {
    Executor(ExecutorCostsError),
    Store(StoreError),
    Unobtainable { count: u64, reason: Reason },
    /// A point no record holds: the job has not measured it yet.
    Unrecorded { count: u64 },
    /// More took no longer: `(count, seconds)` each.
    Flat { points: [(u64, f64); 2] },
}

impl fmt::Display for CeilingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Executor(error) => write!(formatter, "{error}"),
            Self::Store(error) => write!(formatter, "a ceiling's record: {error}"),
            Self::Unobtainable { count, reason } => write!(formatter, "a point of {count} is unobtainable: {reason}"),
            Self::Unrecorded { count } => write!(formatter, "no record of a point of {count}"),
            Self::Flat { points: [first, second] } => write!(
                formatter,
                "{} took {:.3e} s, no longer than {} took {:.3e} s",
                second.0, second.1, first.0, first.1
            ),
        }
    }
}

impl std::error::Error for CeilingError {}

impl From<ExecutorCostsError> for CeilingError {
    fn from(error: ExecutorCostsError) -> Self {
        Self::Executor(error)
    }
}

impl From<StoreError> for CeilingError {
    fn from(error: StoreError) -> Self {
        Self::Store(error)
    }
}

/// The line through two measured points `(count, seconds)` of a figure
/// that rises with its count ([`Sums::fit`]); none where more took no
/// longer.
fn rising(points: [(u64, f64); 2]) -> Option<Terms<2>> {
    let mut sums = Sums::default();
    for (count, seconds) in points {
        sums.add([1., count as f64], seconds, 1.);
    }
    sums.fit().and_then(Result::ok).filter(|terms| terms.slope() > 0.)
}

/// A bank group's record as a landing launch converts it: each routed
/// tensor's stored form into its resident one. What a convert ceiling's
/// points are requested by (`PointRequest::Convert`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ConvertForm {
    pub record: RecordTensors<RecordTensor>,
}

impl ConvertForm {
    /// The landing launch converting every routed tensor of
    /// [`CONVERTED_RECORDS`] staging records into as many records, of one
    /// row's one choice (`K` 1), an up-only record's gate views empty in its
    /// up's elements.
    pub(super) fn land(&self) -> Formation<routed_land::Entry> {
        let RecordTensors { gate, up, down } = self.record;
        let gate = gate.unwrap_or(up);
        Formation::new(
            routed_land::native_entry_with(routed_land::Elements {
                SG: gate.source,
                SU: up.source,
                SD: down.source,
                UG: gate.resident,
                UU: up.resident,
                UD: down.resident,
                A: Element::bf16(),
            }),
            &[("K", 1)],
        )
    }

    fn key(&self, executor: &seismic::Identity, backend: seismic::BackendName, tensor_ops: bool, converted: u64) -> Result<PointKey, ExecutorCostsError> {
        // Measured with any load beside it holding its own traffic
        // (`SCHEMA`).
        let mut configuration = named(&[("convert", CONVERTED_RECORDS), SCHEMA]);
        for (index, (_, tensor)) in self.record.iter().enumerate() {
            configuration.extend(named(&[(&format!("{index}.n"), tensor.matrix[0]), (&format!("{index}.k"), tensor.matrix[1])]));
        }
        Ok(PointKey {
            subject: seismic::PointSubject::executor(executor),
            kernels: vec![self.land().identity(backend, tensor_ops)?],
            configuration,
            point: named(&[("converted", converted)]),
        })
    }
}

impl ConvertForm {
    /// The form the measurement job reads a machine's convert on, of no
    /// model: gate, up and down at about a catalog expert's size, stored as
    /// Q4_K and resident as `backend` keeps it; none on a backend with no
    /// convert, which streams nothing. A streamed estimate prices a record's
    /// landing by its bytes at this form's rate
    /// ([`Self::stored_byte_seconds`]).
    pub(crate) fn reference(backend: seismic::BackendName) -> Result<Option<Self>, ExecutorCostsError> {
        let convert = seismic::generated::native_implementation_for_backend::<routed_land::Entry>(backend)
            .map_err(|cause| failed("routed_land")(&cause))?;
        if convert.is_none() {
            return Ok(None);
        }
        let source = Element::named("gguf_q4_k").expect("the registry names Q4_K's stored form");
        let resident = super::executor_costs::chain_element(backend)
            .ok_or_else(|| ExecutorCostsError::new(format!("{backend:?} keeps no Q4_K weights resident")))?;
        let tensor = RecordTensor { source, resident, matrix: [512, 2048] };
        // Down as its layer holds it, `[hidden, features]`: the launch's
        // staging and records of down are `[hidden, features]`.
        let down = RecordTensor { matrix: [tensor.matrix[1], tensor.matrix[0]], ..tensor };
        Ok(Some(Self { record: RecordTensors { gate: Some(tensor), up: tensor, down } }))
    }

    /// `record_seconds`, this form's convert of a record, over its stored
    /// bytes.
    pub(crate) fn stored_byte_seconds(&self, record_seconds: f64) -> Result<f64, ExecutorCostsError> {
        let bytes = self
            .record
            .iter()
            .map(|(_, tensor)| tensor.stored_bytes())
            .sum::<Result<u64, _>>()
            .map_err(|cause| failed("the reference convert form")(&cause))?;
        Ok(record_seconds / bytes as f64)
    }
}

/// A record store view that treats stored [`Record::Measured`] entries as
/// absent so `measure_all` re-measures and overwrites them, while still
/// honoring [`Record::Unobtainable`]. Used when a stored multi-point line
/// fails its monotonicity / sanity check so a transient measurement glitch
/// can recover instead of locking estimates unavailable permanently.
struct Remeasure<'s>(&'s dyn RecordStore<PointKey>);

impl RecordStore<PointKey> for Remeasure<'_> {
    fn load(&self, key: &PointKey) -> Result<Option<Record>, StoreError> {
        match self.0.load(key)? {
            Some(Record::Measured(_)) => Ok(None),
            other => Ok(other),
        }
    }

    fn store(&self, key: &PointKey, record: &Record) -> Result<(), StoreError> {
        self.0.store(key, record)
    }
}

/// One landing launch's graph (`routed_land`): the first `converted`
/// entries of its landing list, staging record `i` into record `i`, both
/// zero and in the device's own memory, every entry landed and the step's
/// file slot answered before it, so it waits for no host.
fn convert_point(
    charges: &seismic::Charges,
    kernel: &NativeKernel<routed_land::Entry>,
    form: &ConvertForm,
    converted: u64,
) -> Result<Point, ExecutorCostsError> {
    let error = failed("convert point");
    let records = converted.max(1);
    let sequence = 1;
    let shared = |extents: &[u64], set: &[(u64, i32)]| {
        let tensor = Tensor::shared(charges, Element::i32(), extents).map_err(|cause| error(&cause))?;
        for &(index, value) in set {
            tensor.store_release(4 * index, u32::from_ne_bytes(value.to_ne_bytes())).map_err(|cause| error(&cause))?;
        }
        Ok::<_, ExecutorCostsError>(tensor)
    };
    // The step, its file slot of one choice requested and answered, and its
    // landing list of `converted` entries.
    let table = magnitude_kernels::SlotTable::file(1, 1);
    let slot = table.lane(sequence as u64, 0);
    let file = [(slot + constants::SLOT_REQUEST, sequence), (slot + constants::SLOT_ANSWER, sequence)];
    let landing = [(constants::LANDING_HEAD, sequence), (constants::LANDING_HEAD + 1, converted as i32)]
        .into_iter()
        .chain((0..records).flat_map(|entry| {
            let at = magnitude_kernels::constants::LANDING_ENTRY(entry);
            [(at + constants::LANDING_FROM, entry as i32), (at + constants::LANDING_TO, entry as i32)]
        }))
        .collect::<Vec<_>>();
    let mut graph = charges.device().native_graph();
    let mut port = |element, extents: &[u64]| graph.port(element, extents).map_err(|cause| error(&cause));
    let step = port(Element::i32(), &[constants::STEP_WORDS])?;
    let mut file_port = port(Element::i32(), &table.extents())?;
    let mut sources = port(Element::i32(), &[constants::SOURCE_ROWS, 1, 1])?;
    let policy = port(Element::i32(), &[constants::POLICY_WORDS])?;
    let mut list = port(Element::i32(), &[magnitude_kernels::constants::LANDING_ENTRY(records)])?;
    let grid = port(Element::i32(), &[3])?;
    // An up-only record's gate views hold no record, in its up's form.
    let RecordTensors { gate, up, down } = form.record;
    let tensors = [(gate.unwrap_or(up), if gate.is_some() { records } else { 0 }), (up, records), (down, records)];
    // The staging and the records of each tensor, in the tensors' own forms
    // and extents the bank lays them out in (`RecordTensor`).
    let [staging_gate, staging_up, staging_down] = tensors.map(|(tensor, held)| {
        let (element, extents) = tensor.stored_tensor(held);
        port(element, &extents)
    });
    let [gate_records, up_records, down_records] = tensors.map(|(tensor, held)| {
        let (element, extents) = tensor.resident_tensor(held);
        port(element, &extents)
    });
    let staging = [staging_gate?, staging_up?, staging_down?];
    let [mut gate_records, mut up_records, mut down_records] = [gate_records?, up_records?, down_records?];
    // The launch parks, as the load's does: its park node is bound answered
    // below, as every word it awaits already holds its answer.
    let [_, hidden] = up.matrix;
    let empty_routes = port(Element::i32(), &[0, 1])?;
    let empty_weights = port(Element::f32(), &[0, 1])?;
    let empty_norm = port(Element::bf16(), &[0, hidden])?;
    let mut empty_site = port(Element::i32(), &[0, 0])?;
    let mut empty_site_rows = port(Element::f32(), &[0, constants::VERIFY_ROWS, hidden])?;
    let park = land_launch(
        &mut graph,
        kernel,
        &[] as &[(&str, u64)],
        routed_land::WorkflowArgs {
            step: step.tensor().into(),
            file: file_port.tensor_mut().into(),
            sources: sources.tensor_mut().into(),
            policy: policy.tensor().into(),
            landing: list.tensor_mut().into(),
            staging_gate: staging[0].tensor().into(),
            staging_up: staging[1].tensor().into(),
            staging_down: staging[2].tensor().into(),
            gate: gate_records.tensor_mut().into(),
            up: up_records.tensor_mut().into(),
            down: down_records.tensor_mut().into(),
            grid: grid.tensor().into(),
            routes: empty_routes.tensor().into(),
            weights: empty_weights.tensor().into(),
            normalized: empty_norm.tensor().into(),
            site: empty_site.tensor_mut().into(),
            site_rows: empty_site_rows.tensor_mut().into(),
        },
        &policy,
    )
    .map_err(|cause| error(&cause))?;
    let mut bound = vec![
        (step, shared(&[constants::STEP_WORDS], &[(constants::STEP_LOW, sequence)])?),
        (file_port, shared(&table.extents(), &file)?),
        (sources, shared(&[constants::SOURCE_ROWS, 1, 1], &[])?),
        (policy, shared(&[constants::POLICY_WORDS], &[])?),
        (list, shared(&[magnitude_kernels::constants::LANDING_ENTRY(records)], &landing)?),
        // The grid the route writes of a step that requested: every group,
        // where the bank places.
        (grid, shared(&[3], &[(0, crate::planning::Placer::Bank.land_groups()), (1, 1), (2, 1)])?),
        (empty_routes, Tensor::zeros(&charges, Element::i32(), &[0, 1]).map_err(|cause| error(&cause))?),
        (empty_weights, Tensor::zeros(&charges, Element::f32(), &[0, 1]).map_err(|cause| error(&cause))?),
        (empty_norm, Tensor::zeros(&charges, Element::bf16(), &[0, hidden]).map_err(|cause| error(&cause))?),
        (empty_site, Tensor::zeros(&charges, Element::i32(), &[0, 0]).map_err(|cause| error(&cause))?),
        (empty_site_rows, Tensor::zeros(&charges, Element::f32(), &[0, constants::VERIFY_ROWS, hidden]).map_err(|cause| error(&cause))?),
    ];
    let zeros = |(element, extents): (Element, [u64; 3])| Tensor::zeros(charges, element, &extents).map_err(|cause| error(&cause));
    for ((staging, records), (tensor, held)) in staging.into_iter().zip([gate_records, up_records, down_records]).zip(tensors) {
        bound.push((staging, zeros(tensor.stored_tensor(held))?));
        bound.push((records, zeros(tensor.resident_tensor(held))?));
    }
    let plan = graph.seal().map_err(|cause| error(&cause))?;
    let mut bindings = plan.bindings();
    for (port, tensor) in &bound {
        bindings.set(charges, port, tensor).map_err(|cause| error(&cause))?;
    }
    bindings.set_answered(park).map_err(|cause| error(&cause))?;
    plan.point(charges, bindings, GraphTiming::Device).map(Point::Graph).map_err(|cause| error(&cause))
}

/// The convert's ceiling on an executor, per bank group: a record of the
/// group's form converted from the device's own memory into it, the
/// slope's seconds through landing launches of one record and of
/// [`CONVERTED_RECORDS`], each timed by the measurement job on the device
/// at its sustained clock and kept in the record store, so a form is
/// measured once per executor. It holds wherever
/// a load lays its conveyor and scratch: what the convert costs at the
/// device's own memory.
#[derive(Clone, Debug, PartialEq)]
pub struct ConvertCosts {
    pub record_seconds: f64,
    /// The convert of a count of records, launches and all.
    pub line: RecordLine,
}

impl ConvertCosts {
    /// `form`'s convert ceiling on `executor` that `store`'s records give,
    /// measuring and forming nothing; why there is none.
    pub fn stored(
        topology: &DeviceTopology,
        executor: &Executor,
        form: ConvertForm,
        store: &dyn RecordStore<PointKey>,
    ) -> Result<Self, CeilingError> {
        let identity = executor_identity(topology, executor)?;
        let [one, most] = [1, CONVERTED_RECORDS].map(|converted| {
            let key = form.key(&identity, executor.backend(), executor.forms_tensor_operations(), converted)?;
            let timing = match store.load(&key)? {
                Some(Record::Measured(timing)) => timing,
                Some(Record::Unobtainable { reason }) => return Err(CeilingError::Unobtainable { count: converted, reason }),
                None => return Err(CeilingError::Unrecorded { count: converted }),
            };
            Ok((converted, timing.median))
        });
        let medians = [one?, most?];
        let line = rising(medians).ok_or(CeilingError::Flat { points: medians })?;
        Ok(Self { record_seconds: line.slope(), line: RecordLine::of(line) })
    }

    /// [`Self::stored`] in its [`Priced`] state, owning the mapping from an
    /// unrecorded point to [`PointRequest::Convert`].
    pub fn priced(
        topology: &DeviceTopology,
        executor: &Executor,
        form: ConvertForm,
        store: &dyn RecordStore<PointKey>,
    ) -> super::Priced<Self> {
        match Self::stored(topology, executor, form, store) {
            Ok(costs) => super::Priced::Measured(costs),
            Err(CeilingError::Unrecorded { .. } | CeilingError::Flat { .. }) => {
                super::Priced::Pending(super::PendingPrices::standing(super::PointRequest::Convert(form)))
            }
            Err(error) => super::Priced::Unavailable(error.to_string()),
        }
    }

    /// Each bank group's convert line of `plan`'s bank in its [`Priced`] state,
    /// derived from [`Self::priced`].
    pub fn priced_lines(
        topology: &DeviceTopology,
        executor: &Executor,
        plan: &ExpertBankPlan,
        store: &dyn RecordStore<PointKey>,
    ) -> super::Priced<Vec<RecordLine>> {
        let mut lines = Vec::new();
        let mut pending = Vec::new();
        for form in Self::forms(plan) {
            match Self::priced(topology, executor, form, store) {
                super::Priced::Measured(costs) => lines.push(costs.line),
                super::Priced::Pending(p) => pending.extend(p.outstanding().requests().cloned()),
                super::Priced::Unavailable(reason) => return super::Priced::Unavailable(reason),
            }
        }
        match super::PendingPrices::new(super::Outstanding { standing: Vec::new(), loads: pending }) {
            Some(pending) => super::Priced::Pending(pending),
            None => super::Priced::Measured(lines),
        }
    }

    /// Each bank group's convert line of `plan`'s bank ([`Self::stored`]).
    pub fn lines(
        topology: &DeviceTopology,
        executor: &Executor,
        plan: &ExpertBankPlan,
        store: &dyn RecordStore<PointKey>,
    ) -> Result<Vec<RecordLine>, CeilingError> {
        Self::forms(plan).map(|form| Ok(Self::stored(topology, executor, form, store)?.line)).collect()
    }

    /// Each streamed layer of `plan`'s bank's convert ceiling, a record's
    /// seconds, by its group's form ([`Self::stored`]).
    pub fn of_bank(
        topology: &DeviceTopology,
        executor: &Executor,
        plan: &ExpertBankPlan,
        store: &dyn RecordStore<PointKey>,
    ) -> Result<Vec<f64>, CeilingError> {
        let groups = Self::forms(plan)
            .map(|form| Ok(Self::stored(topology, executor, form, store)?.record_seconds))
            .collect::<Result<Vec<_>, CeilingError>>()?;
        Ok(plan.layers().iter().map(|layer| groups[layer.group]).collect())
    }

    /// Each group's form of `plan`'s bank, in group order: what the convert
    /// ceilings are requested by (`PointRequest::Convert`).
    pub fn forms(plan: &ExpertBankPlan) -> impl Iterator<Item = ConvertForm> + '_ {
        plan.groups().iter().map(|members| ConvertForm { record: members.record })
    }
}

impl ConvertForm {
    /// Peak memory demand of [`Self::measure`] across one landing launch at
    /// [`CONVERTED_RECORDS`], rounded to `granularity` (the backend's native
    /// allocation granularity, `>= 1`), so a caller beside a live bank can
    /// pre-claim its room via [`crate::memory::ledger::DeviceLedgers::claim_measurement`].
    pub fn measure_demand(&self, granularity: u64) -> Result<crate::memory::ClaimDemand, ExecutorCostsError> {
        let error = failed("convert measure demand");
        let granularity = granularity.max(1);
        let round = |bytes: u64| bytes.next_multiple_of(granularity);
        let records = CONVERTED_RECORDS;
        let RecordTensors { gate, up, down } = self.record;
        let tensors = [(gate.unwrap_or(up), if gate.is_some() { records } else { 0 }), (up, records), (down, records)];
        let mut device = 0u64;
        for (tensor, held) in tensors {
            if held == 0 {
                continue;
            }
            let (stored_el, stored_ext) = tensor.stored_tensor(held);
            let stored_bytes = stored_el.canonical_byte_len(&stored_ext).map_err(|cause| error(&cause))?;
            let (resident_el, resident_ext) = tensor.resident_tensor(held);
            let resident_bytes = resident_el.canonical_byte_len(&resident_ext).map_err(|cause| error(&cause))?;
            device = device
                .checked_add(round(stored_bytes))
                .and_then(|total| total.checked_add(round(resident_bytes)))
                .ok_or_else(|| error(&"convert demand overflows u64"))?;
        }
        let table = magnitude_kernels::SlotTable::file(1, 1);
        let file_words: u64 = table.extents().iter().product();
        let shared_words = constants::STEP_WORDS
            + file_words
            + constants::SOURCE_ROWS
            + constants::POLICY_WORDS
            + magnitude_kernels::constants::LANDING_ENTRY(records)
            + 3;
        Ok(crate::memory::ClaimDemand {
            device,
            shared: round(4 * shared_words),
            ..crate::memory::ClaimDemand::default()
        })
    }

    /// Measure the form's points in the measurement job (`walks`): landing
    /// launches of one record and of [`CONVERTED_RECORDS`], consuming the
    /// kernel formed on the job's worker pool.
    pub(super) fn measure(&self, walks: &mut Walks<'_, '_>) -> Result<(), ExecutorCostsError> {
        walks.bounded();
        let (device, charges) = (walks.device(), walks.charges());
        let store = walks.store();
        let remeasuring = matches!(
            ConvertCosts::stored(device.topology(), device.info(), *self, store),
            Err(CeilingError::Flat { .. })
        );
        let remeasure = Remeasure(store);
        let target: &dyn RecordStore<PointKey> = if remeasuring { &remeasure } else { store };
        let mut all_measured = true;
        let mut last_key = None;
        for converted in [1, CONVERTED_RECORDS] {
            let key = self.key(&walks.identity(), device.backend(), device.info().forms_tensor_operations(), converted)?;
            last_key = Some(key.clone());
            all_measured &= walks.time_convert_in(key, self, target, move |kernel| {
                convert_point(charges, kernel, self, converted)
            });
        }
        if remeasuring && all_measured {
            if let Err(error @ CeilingError::Flat { .. }) =
                ConvertCosts::stored(device.topology(), device.info(), *self, store)
            {
                if let Some(key) = last_key {
                    let _ = store.store(&key, &Record::Unobtainable { reason: Reason::new(error.to_string()) });
                }
            }
        }
        Ok(())
    }
}

/// The blocks a copy over the link takes (`routed_copy` reading host
/// storage in place into device memory: a prompt fill's tier copy): the
/// fewest whose reads reach the link's rate, `⌈R_link / r_block⌉`, from a
/// copy of [`TIER_COPY_PROBE`] on one block (`r_block`) and on a list's
/// whole grid (`magnitude_kernels::LIST_BLOCKS`; `R_link`: the link, every
/// block's reads in flight). More blocks move no faster and
/// take the SMs compute beside them needs: a 59 MB copy on 512 blocks hid
/// 2% of itself under the 35B's expert pass on an RTX 3090, on 2 blocks 78%,
/// each at the link's 11.8–11.9 GB/s, one block's 6.40 GB/s. Both points
/// are kept in the record store, so the count is measured once per executor.
///
/// A copy on the device's transfer queue also takes from the device's work
/// beside it while it runs: on an RTX 3090 under Vulkan a submission beside
/// a 13 GB/s host-to-device copy starts about 90 µs later and runs 2.9x
/// longer. So the device's work, each run its own submission, is timed
/// alone and beside such a copy ([`Self::stall_share`]), both kept in the
/// record store.
///
/// The transfer queue's own line, a batch's latency and its seconds a byte
/// ([`Self::transfer`]), is what a promotion's copy takes: timed from a
/// batch's issue to its completion, of one of the probe's records and of
/// all of them, so its depth (the batches a promotion keeps in flight,
/// `Copies`) and its rate are the device's, never a constant. Its line the
/// other way ([`Self::back`]), device memory into host memory, is what a
/// release's write-back into the host tier takes, timed alike: a link's
/// two directions need not run at one rate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TierCopyCosts {
    pub blocks: u32,
    /// The probe's copy on a list's whole grid.
    pub whole_seconds: f64,
    /// The share of the device's time a copy on the transfer queue takes
    /// from work queued beside it, for as long as the copy runs: `1 −
    /// alone / beside` of the probe's work submitted back to back.
    pub stall_share: f64,
    /// The transfer queue's line: a batch's latency `λ` and its seconds a
    /// byte, from host memory into device memory.
    pub transfer: ReadLine,
    /// The transfer queue's line the other way, from device memory into
    /// host memory.
    pub back: ReadLine,
    /// Measured aggregate `HostRam` read seconds-per-byte (`1 / B_joint`) when
    /// H2D DMA (`Transfer::copy`) and CPU host-RAM reads (`Sweeps`) run
    /// concurrently on the shared `HostRam` bus.
    ///
    /// `None` when the executor does not share a `HostRam` bus with the host
    /// CPU (`!topology.shares_host_ram_bus(executor)`) or before the concurrent
    /// probe has been recorded (in which case callers fall back conservatively
    /// to `MemoryCosts::byte_seconds`).
    pub concurrent_host_byte_seconds: Option<f64>,
    /// Measured contended H2D DMA seconds-per-byte (`1 / B_dma_contended`)
    /// when CPU host-RAM reads (`Sweeps`) run concurrently on the shared
    /// `HostRam` bus (`TierCopyPoint::ConcurrentDma`).
    ///
    /// `None` when the executor does not share a `HostRam` bus with the host
    /// CPU or before the concurrent probe has been recorded.
    pub concurrent_dma_byte_seconds: Option<f64>,
    /// Measured routed quantized zero-copy read rate (`1 / B_routed_zc`, in
    /// seconds/byte) from host-mapped shared memory using `routed_gate_up`
    /// (`TierCopyPoint::RoutedZeroCopy`), capturing real gathered/quantized
    /// PCIe zero-copy throughput rather than bulk contiguous BF16 reads.
    ///
    /// `None` on backends without a resident quantized chain element.
    pub routed_zerocopy_byte_seconds: Option<f64>,
}

/// Which way a transfer-queue batch copies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    /// Host memory into device memory: a promotion's.
    In,
    /// Device memory into host memory: a write-back's.
    Out,
}

impl Direction {
    /// Its key's configuration name.
    fn name(self) -> &'static str {
        match self {
            Self::In => "transfer_copy",
            Self::Out => "transfer_back",
        }
    }
}

/// Whether the stall probe's queued work runs alone or beside a copy on
/// the transfer queue.
#[derive(Clone, Copy)]
enum Beside {
    Alone,
    Copy,
}

impl Beside {
    fn point(self) -> u64 {
        match self {
            Self::Alone => 0,
            Self::Copy => 1,
        }
    }

    /// The [`TierCopyPoint`] of the stall probe's work run `self`.
    fn named(self) -> TierCopyPoint {
        match self {
            Self::Alone => TierCopyPoint::StallAlone,
            Self::Copy => TierCopyPoint::StallBesideCopy,
        }
    }
}

/// The schema of the points a tool may measure in a load's own process,
/// the tier copy's, its stall's and the convert's, a term of their keys:
/// 2, each taken with the load's traffic held and drained
/// (`ExecutorDomain::hold_expert_traffic`); a record of an earlier schema
/// may have been taken beside the load's copies and reads, so none is read
/// and each is measured again.
const SCHEMA: (&str, u64) = ("schema", 2);

/// The probe a tier copy's blocks are measured over: records of a MiB,
/// enough of them that a launch's fixed cost (about 10 µs) is under 1% of
/// the link's time to copy them (2.8 ms at 12 GB/s).
pub const TIER_COPY_PROBE: (u64, u64) = (32, 1 << 20);

/// The read-only GEMV probe (`[H, F]` bf16 weights = 128 MiB, exceeding even
/// large GPU L2 caches such as RTX 5090's 96 MiB) used to measure
/// `TierCopyCosts::stall_share` beside an async H2D transfer. Unlike a
/// VRAM-write-saturating copy kernel (`routed_copy`), decode GEMV reads
/// weights from VRAM and writes only a single activation row (32 KiB).
pub const STALL_GEMV_PROBE: (u64, u64) = (8192, 8192);

/// The routed quantized zero-copy probe (`(selected_experts, H, F)` = `(8, 4096, 4096)`
/// reading `2 × 8` `Q4_K` gate+up slabs ≈ 151 MiB from host-mapped shared memory
/// via `routed_gate_up`, exceeding even RTX 5090's 96 MiB L2 cache) used to
/// measure real gathered/quantized PCIe zero-copy throughput (`TierCopyPoint::RoutedZeroCopy`).
pub const ROUTED_ZC_PROBE: (u64, u64, u64) = (8, 4096, 4096);

/// A point of [`TierCopyCosts`]: the probe's copy on `blocks`, the stall
/// probe's work, alone or beside a copy on the transfer queue, or one
/// transfer-queue batch of `records` of the probe's records.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TierCopyPoint {
    Copy { blocks: u32 },
    StallAlone,
    StallBesideCopy,
    Transfer { records: u64, direction: Direction },
    ConcurrentDma,
    ConcurrentCpu,
    RoutedZeroCopy,
}

impl fmt::Display for TierCopyPoint {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Copy { blocks } => write!(formatter, "a tier copy on {blocks} blocks"),
            Self::StallAlone => formatter.write_str("the stall probe's work alone"),
            Self::StallBesideCopy => formatter.write_str("the stall probe's work beside a transfer-queue copy"),
            Self::Transfer { records, direction: Direction::In } => write!(formatter, "a transfer-queue batch of {records} probe records into the device"),
            Self::Transfer { records, direction: Direction::Out } => write!(formatter, "a transfer-queue batch of {records} probe records out of the device"),
            Self::ConcurrentDma => formatter.write_str("a transfer-queue batch into the device beside concurrent CPU host-RAM reads"),
            Self::ConcurrentCpu => formatter.write_str("a host-RAM read sweep beside a concurrent transfer-queue copy"),
            Self::RoutedZeroCopy => formatter.write_str("a routed quantized zero-copy expert pass over the link"),
        }
    }
}

/// Why a tier copy's costs could not be had, each point named
/// ([`TierCopyPoint`]).
#[derive(Clone, Debug, PartialEq)]
pub enum TierCopyError {
    Executor(ExecutorCostsError),
    Store(StoreError),
    Unrecorded { point: TierCopyPoint },
    Unobtainable { point: TierCopyPoint, reason: Reason },
    /// The stall probe's work ran faster beside a copy than alone, beyond
    /// both timings' intervals: a bad measurement, never a stall of zero.
    FasterBeside { alone: f64, beside: f64 },
    /// The transfer queue's batches make no line: the whole probe's batch
    /// took less than one record's, or a term is not finite.
    Transfer(InvalidLine),
    /// The concurrent `DMA ∥ CPU` host-RAM contention probe produced a
    /// non-finite or non-positive aggregate throughput.
    ConcurrentHostRead { dma: f64, cpu: f64 },
    /// The routed quantized zero-copy probe produced a non-finite or
    /// non-positive timing.
    RoutedZeroCopy { seconds: f64 },
}

impl fmt::Display for TierCopyError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Executor(error) => write!(formatter, "{error}"),
            Self::Store(error) => write!(formatter, "a tier copy record: {error}"),
            Self::Unrecorded { point } => write!(formatter, "no record of {point}"),
            Self::Unobtainable { point, reason } => write!(formatter, "{point} is unobtainable: {reason}"),
            Self::FasterBeside { alone, beside } => write!(
                formatter,
                "the stall probe ran faster beside a copy ({beside:e} s) than alone ({alone:e} s), beyond both intervals: a bad measurement"
            ),
            Self::Transfer(invalid) => write!(formatter, "the transfer queue's batches: {invalid}"),
            Self::ConcurrentHostRead { dma, cpu } => write!(
                formatter,
                "concurrent DMA ({dma:e} s) and CPU ({cpu:e} s) host-RAM probe produced invalid aggregate bandwidth"
            ),
            Self::RoutedZeroCopy { seconds } => write!(
                formatter,
                "routed quantized zero-copy probe produced invalid duration ({seconds:e} s)"
            ),
        }
    }
}

impl std::error::Error for TierCopyError {}

impl From<ExecutorCostsError> for TierCopyError {
    fn from(error: ExecutorCostsError) -> Self {
        Self::Executor(error)
    }
}

impl From<StoreError> for TierCopyError {
    fn from(error: StoreError) -> Self {
        Self::Store(error)
    }
}

impl TierCopyCosts {
    fn formation() -> Formation<routed_copy::Entry> {
        let (records, bytes) = TIER_COPY_PROBE;
        Formation::new(
            routed_copy::native_entry_with(routed_copy::Elements { U: Element::bool() }),
            &[("S", records), ("D", records), ("L", records), ("N", 1), ("K", bytes)],
        )
    }

    fn key(identity: &seismic::Identity, backend: seismic::BackendName, tensor_ops: bool, blocks: u32) -> Result<PointKey, ExecutorCostsError> {
        let (records, bytes) = TIER_COPY_PROBE;
        Ok(PointKey {
            subject: seismic::PointSubject::executor(identity),
            kernels: vec![Self::formation().identity(backend, tensor_ops)?],
            configuration: named(&[("tier_copy", 1), ("records", records), ("bytes", bytes), SCHEMA]),
            point: named(&[("blocks", u64::from(blocks))]),
        })
    }

    fn stall_formation() -> Formation<dense_output::Entry> {
        let (h, f) = STALL_GEMV_PROBE;
        Formation::new(
            dense_output::native_entry_with(dense_output::Elements {
                A: Element::bf16(),
                DW: Element::bf16(),
            }),
            &[("H", h), ("SN", 1), ("IN", 0), ("F", f), ("DS", 0), ("DB", 0)],
        )
    }

    /// The stall probe's key: a read-only decode GEMV (`dense_output`) over
    /// [`STALL_GEMV_PROBE`] bf16 weights in device memory, each run its own
    /// submission, `beside` an H2D transfer-queue copy.
    fn stall_key(identity: &seismic::Identity, backend: seismic::BackendName, tensor_ops: bool, beside: Beside) -> Result<PointKey, ExecutorCostsError> {
        let (h, f) = STALL_GEMV_PROBE;
        Ok(PointKey {
            subject: seismic::PointSubject::executor(identity),
            kernels: vec![Self::stall_formation().identity(backend, tensor_ops)?],
            configuration: named(&[("copy_stall", 2), ("rows", h), ("cols", f), SCHEMA]),
            point: named(&[("beside_copy", beside.point())]),
        })
    }

    /// A transfer-queue batch's key: `records` of the probe's records
    /// copied `direction`, no kernel taking part.
    fn transfer_key(identity: &seismic::Identity, records: u64, direction: Direction) -> PointKey {
        let (probe, bytes) = TIER_COPY_PROBE;
        PointKey {
            subject: seismic::PointSubject::executor(identity),
            kernels: Vec::new(),
            configuration: named(&[(direction.name(), 1), ("records", probe), ("bytes", bytes), SCHEMA]),
            point: named(&[("batch", records)]),
        }
    }

    /// Key for an H2D transfer-queue batch timed beside concurrent CPU host-RAM
    /// read sweeps on a shared `HostRam` bus.
    fn concurrent_dma_key(identity: &seismic::Identity, readers: u64, span: u64) -> PointKey {
        let (probe, bytes) = TIER_COPY_PROBE;
        PointKey {
            subject: seismic::PointSubject::executor(identity),
            kernels: Vec::new(),
            configuration: named(&[
                ("concurrent_dma", 1),
                ("records", probe),
                ("bytes", bytes),
                ("readers", readers),
                ("span", span),
                SCHEMA,
            ]),
            point: named(&[("batch", probe)]),
        }
    }

    /// Key for a CPU host-RAM read sweep timed beside a concurrent H2D
    /// transfer-queue copy on a shared `HostRam` bus.
    fn concurrent_cpu_key(identity: &seismic::Identity, readers: u64, span: u64) -> PointKey {
        let (probe, bytes) = TIER_COPY_PROBE;
        PointKey {
            subject: seismic::PointSubject::executor(identity),
            kernels: Vec::new(),
            configuration: named(&[
                ("concurrent_cpu", 1),
                ("records", probe),
                ("bytes", bytes),
                ("readers", readers),
                ("span", span),
                SCHEMA,
            ]),
            point: named(&[("bytes", span)]),
        }
    }

    fn routed_zerocopy_formation(element: Element) -> Formation<routed_gate_up::Entry> {
        let (k, h, f) = ROUTED_ZC_PROBE;
        Formation::new(
            routed_gate_up::native_entry_with(routed_gate_up::Elements {
                A: Element::bf16(),
                EGW: element,
                EUW: element,
            }),
            &[
                ("M", 1),
                ("H", h),
                ("E", 1),
                ("K", k),
                ("F", f),
                ("GS", 0),
                ("GR", 0),
                ("US", 0),
                ("UR", 0),
                ("XS", constants::SOURCE_ROWS),
                ("TR", k),
                ("LB", 0),
                ("RHT", 0),
            ],
        )
    }

    /// Key for the routed quantized zero-copy link probe (`routed_gate_up`
    /// reading [`ROUTED_ZC_PROBE`] `Q4_K` gate+up experts from host-mapped
    /// shared memory over PCIe zero-copy).
    fn routed_zerocopy_key(
        identity: &seismic::Identity,
        backend: seismic::BackendName,
        tensor_ops: bool,
        element: Element,
    ) -> Result<PointKey, ExecutorCostsError> {
        let (k, h, f) = ROUTED_ZC_PROBE;
        Ok(PointKey {
            subject: seismic::PointSubject::executor(identity),
            kernels: vec![Self::routed_zerocopy_formation(element).identity(backend, tensor_ops)?],
            configuration: named(&[("routed_zerocopy", 1), ("selected", k), ("hidden", h), ("features", f), SCHEMA]),
            point: named(&[("rows", 1)]),
        })
    }

    /// Total quantized host-mapped weight bytes read by one [`ROUTED_ZC_PROBE`]
    /// `routed_gate_up` launch (`tier_gate` + `tier_up`).
    fn routed_zerocopy_bytes(element: Element) -> Result<u64, ExecutorCostsError> {
        let (k, h, f) = ROUTED_ZC_PROBE;
        let one = element
            .canonical_byte_len(&[k, f, h])
            .map_err(|cause| failed("routed zero-copy probe bytes")(&cause))?;
        Ok(2 * one)
    }

    /// Measured bulk contiguous host-mapped SM-pull seconds-per-byte
    /// (`routed_copy` `whole_seconds` over `TIER_COPY_PROBE`), or `None` if
    /// not positive/finite.
    pub fn sm_pull_bulk_byte_seconds(&self) -> Option<f64> {
        let probe_bytes = (TIER_COPY_PROBE.0 * TIER_COPY_PROBE.1) as f64;
        if self.whole_seconds.is_finite() && self.whole_seconds > 0.0 && probe_bytes > 0.0 {
            Some(self.whole_seconds / probe_bytes)
        } else {
            None
        }
    }

    /// Measured SM-staging seconds-per-byte over the host-device link: prefers
    /// the measured routed zero-copy probe (`routed_zerocopy_byte_seconds`),
    /// falling back to the measured GPU-SM bulk copy probe (`whole_seconds` over
    /// `TIER_COPY_PROBE`), or `None` if neither is positive/finite.
    pub fn sm_stage_byte_seconds(&self) -> Option<f64> {
        if let Some(measured) = self.routed_zerocopy_byte_seconds {
            if measured.is_finite() && measured > 0.0 {
                return Some(measured);
            }
        }
        let probe_bytes = (TIER_COPY_PROBE.0 * TIER_COPY_PROBE.1) as f64;
        if self.whole_seconds.is_finite() && self.whole_seconds > 0.0 && probe_bytes > 0.0 {
            Some(self.whole_seconds / probe_bytes)
        } else {
            None
        }
    }

    /// Effective zero-copy seconds-per-byte for routed quantized experts over
    /// the host-device link: the slower (larger s/B) of the measured routed
    /// zero-copy kernel probe and `fallback_s_per_byte` (from `ExpertLines`),
    /// so bulk contiguous BF16 link rates never overstate gathered quantized
    /// zero-copy throughput.
    pub fn effective_zerocopy_byte_seconds(&self, fallback_s_per_byte: f64) -> f64 {
        match self.routed_zerocopy_byte_seconds {
            Some(measured) if measured.is_finite() && measured > 0.0 => {
                if fallback_s_per_byte.is_finite() && fallback_s_per_byte > 0.0 {
                    measured.max(fallback_s_per_byte)
                } else {
                    measured
                }
            }
            _ => fallback_s_per_byte,
        }
    }

    /// Effective aggregate `HostRam` read seconds-per-byte (`1 / B_joint`)
    /// under concurrent `DMA ∥ CPU` traffic: the measured concurrent probe
    /// value when available (clamped below at `host_memory_byte_seconds`, since
    /// concurrent traffic cannot exceed uncontended `HostRam` bandwidth), or
    /// the conservative analytical fallback `host_memory_byte_seconds` when not
    /// yet probed.
    pub fn joint_host_byte_seconds(&self, host_memory_byte_seconds: f64) -> f64 {
        self.concurrent_host_byte_seconds
            .map_or(host_memory_byte_seconds, |measured| measured.max(host_memory_byte_seconds))
    }

    /// The costs on `executor` that `store`'s records give, measuring and
    /// forming nothing; why there are none: a load copies on a list's whole
    /// grid until the job has measured them.
    pub fn stored(topology: &DeviceTopology, executor: &Executor, store: &dyn RecordStore<PointKey>) -> Result<Self, TierCopyError> {
        let (backend, tensor_ops, identity) = (executor.backend(), executor.forms_tensor_operations(), executor_identity(topology, executor)?);
        let grid = magnitude_kernels::LIST_BLOCKS;
        let timing = |key: PointKey, point: TierCopyPoint| match store.load(&key)? {
            Some(Record::Measured(timing)) => Ok(timing),
            Some(Record::Unobtainable { reason }) => Err(TierCopyError::Unobtainable { point, reason }),
            None => Err(TierCopyError::Unrecorded { point }),
        };
        let median = |key: PointKey, point: TierCopyPoint| timing(key, point).map(|timing| timing.median);
        let [one, whole] = [1, grid].map(|blocks| median(Self::key(&identity, backend, tensor_ops, blocks)?, TierCopyPoint::Copy { blocks }));
        let [one, whole] = [one?, whole?];
        // A block's rate against the link's, `R_link / r_block`, is the one
        // block's time over the whole grid's.
        let blocks = (one / whole).ceil().clamp(1., f64::from(grid)) as u32;
        let [alone, beside] = [Beside::Alone, Beside::Copy].map(|beside| timing(Self::stall_key(&identity, backend, tensor_ops, beside)?, beside.named()));
        let (alone, beside) = (alone?, beside?);
        // The work beside a copy takes at least its time alone. Faster beside
        // it within the timings' intervals, a copy stalls nothing the probe
        // resolves; faster beyond them, the measurement is bad.
        let stall_share = match beside.median >= alone.median {
            true => 1. - alone.median / beside.median,
            false => match (alone.interval, beside.interval) {
                (Some((alone_low, _)), Some((_, beside_high))) if beside_high < alone_low => {
                    return Err(TierCopyError::FasterBeside { alone: alone.median, beside: beside.median });
                }
                _ => 0.,
            },
        };
        // Each way's line through a batch of one record and one of every
        // record: the records past the first are its slope, what the first
        // leaves its latency.
        let (records, bytes) = TIER_COPY_PROBE;
        let line = |direction: Direction| {
            let [lone, full] = [1, records].map(|batch| median(Self::transfer_key(&identity, batch, direction), TierCopyPoint::Transfer { records: batch, direction }));
            let (lone, full) = (lone?, full?);
            let byte_seconds = (full - lone) / ((records - 1) * bytes) as f64;
            ReadLine::new((lone - bytes as f64 * byte_seconds).max(0.), byte_seconds).map_err(TierCopyError::Transfer)
        };
        let (transfer, back) = (line(Direction::In)?, line(Direction::Out)?);
        let (concurrent_host_byte_seconds, concurrent_dma_byte_seconds) = if topology.shares_host_ram_bus(executor) {
            let readers = MemoryCosts::readers(topology);
            let span = MemoryCosts::span(topology);
            let dma = median(Self::concurrent_dma_key(&identity, readers, span), TierCopyPoint::ConcurrentDma)?;
            let cpu = median(Self::concurrent_cpu_key(&identity, readers, span), TierCopyPoint::ConcurrentCpu)?;
            let b_dma = (records * bytes) as f64 / dma;
            let b_cpu = span as f64 / cpu;
            let b_joint = b_dma + b_cpu;
            if !b_joint.is_finite() || b_joint <= 0. || !b_dma.is_finite() || b_dma <= 0. {
                return Err(TierCopyError::ConcurrentHostRead { dma, cpu });
            }
            (Some(1. / b_joint), Some(1. / b_dma))
        } else {
            (None, None)
        };
        let routed_zerocopy_byte_seconds = match super::executor_costs::chain_element(backend) {
            Some(element) => {
                let zc_seconds = median(
                    Self::routed_zerocopy_key(&identity, backend, tensor_ops, element)?,
                    TierCopyPoint::RoutedZeroCopy,
                )?;
                let zc_bytes = Self::routed_zerocopy_bytes(element)? as f64;
                if !zc_seconds.is_finite() || zc_seconds <= 0. || zc_bytes <= 0. {
                    return Err(TierCopyError::RoutedZeroCopy { seconds: zc_seconds });
                }
                Some(zc_seconds / zc_bytes)
            }
            None => None,
        };
        Ok(Self {
            blocks,
            whole_seconds: whole,
            stall_share,
            transfer,
            back,
            concurrent_host_byte_seconds,
            concurrent_dma_byte_seconds,
            routed_zerocopy_byte_seconds,
        })
    }

    /// [`Self::stored`] in its [`Priced`] state, owning the mapping from an
    /// unrecorded point to [`PointRequest::TierCopy`].
    pub fn priced(
        topology: &DeviceTopology,
        executor: &Executor,
        store: &dyn RecordStore<PointKey>,
    ) -> super::Priced<Self> {
        match Self::stored(topology, executor, store) {
            Ok(costs) => super::Priced::Measured(costs),
            Err(
                TierCopyError::Unrecorded { .. }
                | TierCopyError::FasterBeside { .. }
                | TierCopyError::Transfer(_)
                | TierCopyError::ConcurrentHostRead { .. }
                | TierCopyError::RoutedZeroCopy { .. },
            ) => super::Priced::Pending(super::PendingPrices::standing(super::PointRequest::TierCopy)),
            Err(error) => super::Priced::Unavailable(error.to_string()),
        }
    }

    /// The link's ceiling, a byte's seconds: the whole grid's copy from
    /// host memory the device reads in place into device memory, every block
    /// keeping its reads in flight, what the link carries at its peak.
    pub fn link_byte_seconds(&self) -> f64 {
        let (records, bytes) = TIER_COPY_PROBE;
        self.whole_seconds / (records * bytes) as f64
    }

    /// Peak memory demand of [`Self::measure`], rounded to `granularity` (the
    /// backend's native allocation granularity, `>= 1`): during `Beside::Copy`,
    /// the transfer queue's `copied` (shared) and `into` (device) live beside
    /// `stall_gemv_point`'s `[H, F]` bf16 weight matrix and small activation
    /// buffers in device memory.
    pub fn measure_demand(granularity: u64) -> crate::memory::ClaimDemand {
        let granularity = granularity.max(1);
        let round = |bytes: u64| bytes.next_multiple_of(granularity);
        let (records, bytes) = TIER_COPY_PROBE;
        let probe = records * bytes;
        let (h, f) = STALL_GEMV_PROBE;
        let gemv_weights = h * f * 2;
        let small = h * 4 + f * 2 + 4 + h * 4;
        // Routed quantized zero-copy probe (~151 MiB Q4_K in shared host memory
        // + ~19 MiB resident dummy slot in device memory, conservative 1 B/param bound).
        let (zc_k, zc_h, zc_f) = ROUTED_ZC_PROBE;
        let zc_shared = 2 * zc_k * zc_h * zc_f;
        let zc_device = 2 * zc_h * zc_f + zc_k * zc_f * 2;
        crate::memory::ClaimDemand {
            device: (round(probe) + round(gemv_weights) + round(small)).max(round(zc_device)),
            shared: round(probe).max(round(zc_shared)),
            ..crate::memory::ClaimDemand::default()
        }
    }

    /// Measure the copy in the measurement job (`walks`), on a device with
    /// host storage it reads in place (a linked host tier's): on one block
    /// and on a list's whole grid, the kernel formed with the first
    /// attempted; then the stall probe's work alone and beside a copy the
    /// transfer queue runs throughout ([`Self::stall_share`]). Why the
    /// device has no transfer queue fails it.
    pub(super) fn measure(walks: &mut Walks<'_, '_>) -> Result<(), ExecutorCostsError> {
        walks.bounded();
        let (device, charges) = (walks.device(), walks.charges());
        let store = walks.store();
        let initial = Self::stored(device.topology(), device.info(), store);
        let remeasuring_transfer = matches!(initial, Err(TierCopyError::Transfer(_)));
        let remeasuring_stall = matches!(initial, Err(TierCopyError::FasterBeside { .. }));
        let remeasure = Remeasure(store);
        let formed = OnceCell::<Result<NativeKernel<routed_copy::Entry>, ExecutorCostsError>>::new();
        for blocks in [1, magnitude_kernels::LIST_BLOCKS] {
            let key = Self::key(&walks.identity(), device.backend(), device.info().forms_tensor_operations(), blocks)?;
            let formed = &formed;
            walks.time(key, true, move || {
                let kernel = formed
                    .get_or_init(|| Self::formation().form(device, None))
                    .as_ref()
                    .map_err(|error| Unformed::Never(error.clone()))?;
                tier_copy_point(charges, kernel, blocks).map_err(Unformed::Now)
            });
        }
        let error = failed("the stall probe's copy");
        let transfer = seismic::Transfer::new(device).map_err(|cause| error(&cause))?;
        let (records, bytes) = TIER_COPY_PROBE;
        let shape = [records, 1, bytes];
        let copied = Tensor::shared(charges, Element::bool(), &shape).map_err(|cause| error(&cause))?;
        let into = Tensor::zeros(charges, Element::bool(), &shape).map_err(|cause| error(&cause))?;
        // The transfer queue's batches each way, of one record and of every
        // one, each timed from its issue to its completion.
        let transfer_store: &dyn RecordStore<PointKey> = if remeasuring_transfer { &remeasure } else { store };
        let mut all_transfer_measured = true;
        let mut last_transfer_key = None;
        for direction in [Direction::In, Direction::Out] {
            let (source, destination) = match direction {
                Direction::In => (&copied, &into),
                Direction::Out => (&into, &copied),
            };
            for batch in [1, records] {
                let transfer = &transfer;
                let key = Self::transfer_key(&walks.identity(), batch, direction);
                last_transfer_key = Some(key.clone());
                all_transfer_measured &= walks.time_host_in(key, transfer_store, move || {
                    Ok(TransferBatches { transfer, source, destination, records: batch })
                });
            }
        }
        if remeasuring_transfer && all_transfer_measured {
            if let Err(error @ TierCopyError::Transfer(_)) = Self::stored(device.topology(), device.info(), store) {
                if let Some(key) = last_transfer_key {
                    let _ = store.store(&key, &Record::Unobtainable { reason: Reason::new(error.to_string()) });
                }
            }
        }
        // The device's read-only GEMV work queued alone, then beside a copy the
        // transfer queue runs throughout its timing.
        let stall_formed = OnceCell::<Result<NativeKernel<dense_output::Entry>, ExecutorCostsError>>::new();
        let stall_store: &dyn RecordStore<PointKey> = if remeasuring_stall { &remeasure } else { store };
        let mut all_stall_measured = true;
        let mut last_stall_key = None;
        for beside in [Beside::Alone, Beside::Copy] {
            let key = Self::stall_key(&walks.identity(), device.backend(), device.info().forms_tensor_operations(), beside)?;
            last_stall_key = Some(key.clone());
            let stall_formed = &stall_formed;
            let point = move || {
                let kernel = stall_formed
                    .get_or_init(|| Self::stall_formation().form(device, None))
                    .as_ref()
                    .map_err(|error| Unformed::Never(error.clone()))?;
                stall_gemv_point(charges, kernel).map_err(Unformed::Now)
            };
            // Timed with no compile beside it; beside a copy, its record kept
            // only where the copy ran throughout ([`Copying`]).
            match beside {
                Beside::Alone => all_stall_measured &= walks.time_in(key, true, stall_store, point),
                Beside::Copy => {
                    let copying = Copying::start(&transfer, &copied, &into, stall_store);
                    all_stall_measured &= walks.time_in(key, true, &copying, point);
                    copying.stop().map_err(|cause| error(&cause))?;
                }
            }
        }
        if remeasuring_stall && all_stall_measured {
            if let Err(error @ TierCopyError::FasterBeside { .. }) = Self::stored(device.topology(), device.info(), store) {
                if let Some(key) = last_stall_key {
                    let _ = store.store(&key, &Record::Unobtainable { reason: Reason::new(error.to_string()) });
                }
            }
        }
        // When `executor` transfers from `HostRam` to `DeviceMemory` over a
        // shared `HostRam` bus alongside host CPU readers, measure concurrent
        // `DMA ∥ CPU` throughput (`ConcurrentDma` and `ConcurrentCpu`).
        if device.topology().shares_host_ram_bus(device.info()) {
            let remeasuring_concurrent = matches!(initial, Err(TierCopyError::ConcurrentHostRead { .. }));
            let concurrent_store: &dyn RecordStore<PointKey> = if remeasuring_concurrent { &remeasure } else { store };
            let readers = MemoryCosts::readers(device.topology());
            let span = MemoryCosts::span(device.topology());
            let dma_key = Self::concurrent_dma_key(&walks.identity(), readers, span);
            let cpu_key = Self::concurrent_cpu_key(&walks.identity(), readers, span);
            let need_dma = matches!(concurrent_store.load(&dma_key), Ok(None));
            let need_cpu = matches!(concurrent_store.load(&cpu_key), Ok(None));
            if need_dma || need_cpu {
                let readers_usize = usize::try_from(readers)
                    .map_err(|_| ExecutorCostsError::new(format!("{readers} readers exceed the host")))?;
                let words = std::sync::Arc::new(Sweeps::written((span / 8) as usize, readers_usize));
                let mut all_concurrent_measured = true;
                if need_dma {
                    let (transfer, source, destination) = (&transfer, &copied, &into);
                    let sweeping = Sweeping::start(words.clone(), readers_usize.saturating_sub(1).max(1), concurrent_store);
                    all_concurrent_measured &= walks.time_host_in(dma_key, &sweeping, move || {
                        Ok(TransferBatches { transfer, source, destination, records })
                    });
                    sweeping.stop();
                }
                if need_cpu {
                    let copying = Copying::start(&transfer, &copied, &into, concurrent_store);
                    let words_slice = words.as_slice();
                    all_concurrent_measured &= walks.time_host_in(cpu_key.clone(), &copying, move || {
                        Ok(Sweeps { words: words_slice, readers: readers_usize })
                    });
                    copying.stop().map_err(|cause| error(&cause))?;
                }
                if remeasuring_concurrent && all_concurrent_measured {
                    if let Err(error @ TierCopyError::ConcurrentHostRead { .. }) = Self::stored(device.topology(), device.info(), store) {
                        let _ = store.store(&cpu_key, &Record::Unobtainable { reason: Reason::new(error.to_string()) });
                    }
                }
            }
        }
        // Measure true routed quantized zero-copy throughput over the link
        // using `routed_gate_up` reading `Q4_K` gate+up slabs from host-mapped
        // shared memory (`TierCopyPoint::RoutedZeroCopy`).
        if let Some(element) = super::executor_costs::chain_element(device.backend()) {
            let remeasuring_zc = matches!(initial, Err(TierCopyError::RoutedZeroCopy { .. }));
            let zc_store: &dyn RecordStore<PointKey> = if remeasuring_zc { &remeasure } else { store };
            let key = Self::routed_zerocopy_key(
                &walks.identity(),
                device.backend(),
                device.info().forms_tensor_operations(),
                element,
            )?;
            let zc_formed = OnceCell::<Result<NativeKernel<routed_gate_up::Entry>, ExecutorCostsError>>::new();
            let measured = walks.time_in(key.clone(), true, zc_store, move || {
                let kernel = zc_formed
                    .get_or_init(|| Self::routed_zerocopy_formation(element).form(device, None))
                    .as_ref()
                    .map_err(|error| Unformed::Never(error.clone()))?;
                routed_zerocopy_point(charges, kernel, element).map_err(Unformed::Now)
            });
            if remeasuring_zc && measured {
                if let Err(error @ TierCopyError::RoutedZeroCopy { .. }) = Self::stored(device.topology(), device.info(), store) {
                    let _ = store.store(&key, &Record::Unobtainable { reason: Reason::new(error.to_string()) });
                }
            }
        }
        Ok(())
    }

    /// The device time a copy taking `time` on the transfer queue takes
    /// from the work beside it ([`Self::stall_share`]), in `time`'s unit.
    pub fn stall(&self, time: f64) -> f64 {
        time * self.stall_share
    }

    /// The batches of one `bytes`-byte record each the transfer queue keeps
    /// in flight so it never idles between them: one running, and enough
    /// behind it to cover a batch's latency at the queue's rate, at least 2
    /// so double-buffering always keeps a batch queued behind the running DMA
    /// transfer to hide host wakeup latency,
    /// `max(2, 1 + ⌈λ / (b · s)⌉)` ([`Self::transfer`]). A due copy then
    /// waits behind at most that many records.
    pub fn depth(&self, bytes: u64) -> usize {
        let record = self.transfer.transfer_seconds(bytes as f64);
        assert!(record > 0., "a record of {bytes} bytes crosses the transfer queue in no time");
        (1 + (self.transfer.latency_seconds() / record).ceil() as usize).max(2)
    }
}

/// A copy the transfer queue runs, batch after batch, from host memory into
/// device memory until stopped: what a promotion is to the device's work
/// beside it. As the store of a point timed beside it, it stops before the
/// point's record is kept, and keeps none where it failed: the point was
/// not timed beside a copy throughout.
struct Copying<'s> {
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    thread: std::sync::Mutex<Option<std::thread::JoinHandle<Result<(), String>>>>,
    store: &'s dyn RecordStore<PointKey>,
}

impl<'s> Copying<'s> {
    fn start(transfer: &seismic::Transfer, copied: &Tensor, into: &Tensor, store: &'s dyn RecordStore<PointKey>) -> Self {
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (transfer, copied, into, stopping) = (transfer.clone(), copied.clone(), into.clone(), stop.clone());
        let thread = seismic::threads::spawn("measurement-copies", move || {
            while !stopping.load(std::sync::atomic::Ordering::Relaxed) {
                let run = seismic::TransferRun { source: &copied, source_offset: 0, destination: &into, destination_offset: 0, bytes: copied.byte_len() };
                let value = transfer.copy(&[seismic::TransferItem::Run(run)]).map_err(|error| error.to_string())?;
                while !transfer.wait(value, std::time::Duration::from_secs(1)).map_err(|error| error.to_string())? {}
            }
            Ok(())
        })
        .expect("invariant violated: the host starts a thread");
        Self { stop, thread: std::sync::Mutex::new(Some(thread)), store }
    }

    /// Stop after the batch running: why it failed, if it did and no stop
    /// before told it.
    fn stop(&self) -> Result<(), String> {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        match self.thread.lock().expect("the copier").take() {
            Some(thread) => thread.join().expect("the copier's panic ends the process"),
            None => Ok(()),
        }
    }
}

impl Drop for Copying<'_> {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

impl RecordStore<PointKey> for Copying<'_> {
    fn load(&self, key: &PointKey) -> Result<Option<Record>, StoreError> {
        self.store.load(key)
    }

    fn store(&self, key: &PointKey, record: &Record) -> Result<(), StoreError> {
        self.stop().map_err(|cause| StoreError(format!("the copy beside the point failed: {cause}")))?;
        self.store.store(key, record)
    }
}

/// Host-RAM read sweeps run continuously across background reader threads until
/// stopped: what concurrent CPU-site traffic is to an H2D DMA transfer sharing
/// the physical `HostRam` bus. Mirrors [`Copying`]: stops and joins all reader
/// threads before storing the timed point's record and on drop.
struct Sweeping<'s> {
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    threads: std::sync::Mutex<Vec<std::thread::JoinHandle<()>>>,
    store: &'s dyn RecordStore<PointKey>,
}

impl<'s> Sweeping<'s> {
    fn start(words: std::sync::Arc<Vec<u64>>, readers: usize, store: &'s dyn RecordStore<PointKey>) -> Self {
        let readers = readers.max(1);
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let ready = std::sync::Arc::new(std::sync::Barrier::new(readers + 1));
        let mut threads = Vec::with_capacity(readers);
        for reader in 0..readers {
            let (words, stopping, ready) = (words.clone(), stop.clone(), ready.clone());
            let thread = seismic::threads::spawn("measurement-sweeping", move || {
                let range = Sweeps::share(words.len(), readers, reader);
                let share = &words[range];
                ready.wait();
                while !stopping.load(std::sync::atomic::Ordering::Relaxed) {
                    std::hint::black_box(share.iter().fold(0u64, |sum, &word| sum.wrapping_add(word)));
                }
            })
            .expect("invariant violated: the host starts a thread");
            threads.push(thread);
        }
        ready.wait();
        Self { stop, threads: std::sync::Mutex::new(threads), store }
    }

    fn stop(&self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        let threads = std::mem::take(&mut *self.threads.lock().expect("the sweeper"));
        for thread in threads {
            thread.join().expect("the sweeper's panic ends the process");
        }
    }
}

impl Drop for Sweeping<'_> {
    fn drop(&mut self) {
        self.stop();
    }
}

impl RecordStore<PointKey> for Sweeping<'_> {
    fn load(&self, key: &PointKey) -> Result<Option<Record>, StoreError> {
        self.store.load(key)
    }

    fn store(&self, key: &PointKey, record: &Record) -> Result<(), StoreError> {
        self.stop();
        self.store.store(key, record)
    }
}

/// Batches of `records` of [`TIER_COPY_PROBE`]'s records on the transfer
/// queue, from host memory into device memory, one a pass, each waited out
/// before the next is issued: what one batch of a promotion's copies takes.
struct TransferBatches<'a> {
    transfer: &'a seismic::Transfer,
    source: &'a Tensor,
    destination: &'a Tensor,
    records: u64,
}

impl Work for TransferBatches<'_> {
    type Error = String;
    type Pending = Done;
    /// The transfer queue holds no clock a gauge raises.
    type Clock = ();

    fn submit(&self, passes: usize) -> Result<Done, String> {
        let bytes = TIER_COPY_PROBE.1;
        let started = Instant::now();
        for _ in 0..passes {
            let items = (0..self.records)
                .map(|record| {
                    seismic::TransferItem::Run(seismic::TransferRun {
                        source: self.source,
                        source_offset: record * bytes,
                        destination: self.destination,
                        destination_offset: record * bytes,
                        bytes,
                    })
                })
                .collect::<Vec<_>>();
            let value = self.transfer.copy(&items).map_err(|error| error.to_string())?;
            while !self.transfer.wait(value, std::time::Duration::from_secs(1)).map_err(|error| error.to_string())? {}
        }
        Ok(Done(started.elapsed().as_secs_f64()))
    }

    fn calls_per_pass(&self) -> usize {
        1
    }

    /// A batch crosses the link, which no cache of the device's holds.
    fn submit_cold(&self, passes: usize) -> Result<Done, String> {
        self.submit(passes)
    }

    fn cold_calls_per_pass(&self) -> usize {
        1
    }

    fn clock(&self) -> Option<()> {
        None
    }

    fn gauge(&self) -> Result<Box<dyn Gauge<String>>, String> {
        Err("transfer-queue batches hold no clock to gauge".into())
    }
}

/// A copy of [`TIER_COPY_PROBE`]'s records from host-shared memory, read in
/// place over the link as a tier's records are, into device memory on
/// `blocks` blocks, its list staged in device memory as the copy reads it.
fn tier_copy_point(charges: &seismic::Charges, kernel: &NativeKernel<routed_copy::Entry>, blocks: u32) -> Result<Point, ExecutorCostsError> {
    let error = failed("tier copy point");
    let (records, bytes) = TIER_COPY_PROBE;
    let byte = Element::bool();
    let shape = [records, 1, bytes];
    let sequence = 1i32;
    let step = magnitude_kernels::step_words(sequence as u64, 0);
    let words = magnitude_kernels::constants::LIST_ENTRY(records);
    let mut list = vec![0i32; words as usize];
    list[constants::LIST_SEQUENCE as usize] = sequence;
    list[constants::LIST_COUNT as usize] = records as i32;
    for entry in 0..records {
        let at = magnitude_kernels::constants::LIST_ENTRY(entry) as usize;
        list[at + constants::LIST_FROM as usize] = entry as i32;
        list[at + constants::LIST_TO as usize] = entry as i32;
    }
    let i32_bytes = |values: &[i32]| values.iter().flat_map(|word| word.to_le_bytes()).collect::<Vec<_>>();
    let tensors = [
        // Host memory the device reads in place over the link, as a tier's.
        Tensor::shared(charges, byte, &shape).map_err(|cause| error(&cause))?,
        Tensor::from_host(charges, Element::i32(), &[words], &i32_bytes(&list)).map_err(|cause| error(&cause))?,
        Tensor::from_host(charges, Element::i32(), &[constants::STEP_WORDS], &i32_bytes(&step)).map_err(|cause| error(&cause))?,
        Tensor::zeros(charges, byte, &shape).map_err(|cause| error(&cause))?,
        Tensor::from_host(charges, Element::i32(), &[3], &i32_bytes(&[blocks as i32, 1, 1])).map_err(|cause| error(&cause))?,
    ];
    let mut graph = charges.device().native_graph();
    let mut ports = Vec::with_capacity(tensors.len());
    for tensor in &tensors {
        ports.push(graph.port(tensor.element(), &tensor.extents()).map_err(|cause| error(&cause))?);
    }
    let [source_port, list_port, step_port, destination_port, grid_port] = &mut ports[..] else {
        unreachable!("five ports");
    };
    graph
        .enqueue(
            kernel,
            routed_copy::WorkflowArgs {
                source: source_port.tensor().into(),
                list: list_port.tensor().into(),
                step: step_port.tensor().into(),
                destination: destination_port.tensor_mut().into(),
                grid: grid_port.tensor().into(),
            },
        )
        .map_err(|cause| error(&cause))?;
    let plan = graph.seal().map_err(|cause| error(&cause))?;
    let mut bindings = plan.bindings();
    for (port, tensor) in ports.iter().zip(&tensors) {
        bindings.set(charges, port, tensor).map_err(|cause| error(&cause))?;
    }
    plan.point(charges, bindings, GraphTiming::Device).map(Point::Graph).map_err(|cause| error(&cause))
}

/// A read-only decode GEMV (`dense_output`) over [`STALL_GEMV_PROBE`] bf16
/// weights in device memory, submitted as its own queued run so concurrent
/// H2D copies measure real decode-GEMV interference rather than VRAM-write
/// contention.
fn stall_gemv_point(charges: &seismic::Charges, kernel: &NativeKernel<dense_output::Entry>) -> Result<Point, ExecutorCostsError> {
    let error = failed("stall gemv point");
    let (h, f) = STALL_GEMV_PROBE;
    let tensors = [
        Tensor::zeros(charges, Element::f32(), &[1, h]).map_err(|cause| error(&cause))?,
        Tensor::zeros(charges, Element::f32(), &[1, 0]).map_err(|cause| error(&cause))?,
        Tensor::zeros(charges, Element::bf16(), &[1, f]).map_err(|cause| error(&cause))?,
        Tensor::zeros(charges, Element::bf16(), &[h, f]).map_err(|cause| error(&cause))?,
        Tensor::from_host(charges, Element::i32(), &[1], &0i32.to_le_bytes()).map_err(|cause| error(&cause))?,
        Tensor::zeros(charges, Element::f32(), &[0]).map_err(|cause| error(&cause))?,
        Tensor::zeros(charges, Element::f32(), &[0]).map_err(|cause| error(&cause))?,
    ];
    let mut graph = charges.device().native_graph();
    let mut ports = Vec::with_capacity(tensors.len());
    for tensor in &tensors {
        ports.push(graph.port(tensor.element(), &tensor.extents()).map_err(|cause| error(&cause))?);
    }
    let [residual_port, inject_port, product_port, weight_port, rows_port, scale_port, bound_port] = &mut ports[..] else {
        unreachable!("seven ports");
    };
    graph
        .enqueue(
            kernel,
            dense_output::WorkflowArgs {
                residual: residual_port.tensor().into(),
                inject: inject_port.tensor().into(),
                product: product_port.tensor().into(),
                down_weight: weight_port.tensor().into(),
                out_rows: rows_port.tensor().into(),
                down_scale: scale_port.tensor().into(),
                down_bound: bound_port.tensor().into(),
            },
        )
        .map_err(|cause| error(&cause))?;
    let plan = graph.seal().map_err(|cause| error(&cause))?;
    let mut bindings = plan.bindings();
    for (port, tensor) in ports.iter().zip(&tensors) {
        bindings.set(charges, port, tensor).map_err(|cause| error(&cause))?;
    }
    plan.point(charges, bindings, GraphTiming::Queued).map(Point::Graph).map_err(|cause| error(&cause))
}

/// A single-row `routed_gate_up` pass reading [`ROUTED_ZC_PROBE`] distinct
/// quantized experts (`tier_gate` and `tier_up`, both allocated in host-mapped
/// `Tensor::shared` memory) over PCIe zero-copy, measuring real gathered
/// quantized zero-copy throughput on the link.
fn routed_zerocopy_point(
    charges: &seismic::Charges,
    kernel: &NativeKernel<routed_gate_up::Entry>,
    element: Element,
) -> Result<Point, ExecutorCostsError> {
    let error = failed("routed zero-copy point");
    let (k, h, f) = ROUTED_ZC_PROBE;
    let k_usize = usize::try_from(k).map_err(|cause| error(&cause))?;
    let i32_bytes = |values: &[i32]| values.iter().flat_map(|word| word.to_le_bytes()).collect::<Vec<_>>();
    let routes_words: Vec<i32> = (0..k_usize as i32).collect();
    // Negative sources `-2 - slot` direct `routed_gate_up` to read every choice
    // from `tier_gate[slot]` and `tier_up[slot]` in host-mapped shared memory.
    let tier_records: Vec<i32> = (0..k_usize as i32).map(|slot| -2 - slot).collect();
    let sources_words = magnitude_kernels::source_words(&tier_records, &vec![-1; k_usize]);
    let normalized = Tensor::zeros(charges, Element::bf16(), &[1, h]).map_err(|cause| error(&cause))?;
    let routes = Tensor::from_host(charges, Element::i32(), &[1, k], &i32_bytes(&routes_words)).map_err(|cause| error(&cause))?;
    let sources = Tensor::from_host(
        charges,
        Element::i32(),
        &[constants::SOURCE_ROWS, 1, k],
        &i32_bytes(&sources_words),
    )
    .map_err(|cause| error(&cause))?;
    let expert_gate = Tensor::zeros(charges, element, &[1, f, h]).map_err(|cause| error(&cause))?;
    let expert_up = Tensor::zeros(charges, element, &[1, f, h]).map_err(|cause| error(&cause))?;
    let tier_gate = Tensor::shared(charges, element, &[k, f, h]).map_err(|cause| error(&cause))?;
    let tier_up = Tensor::shared(charges, element, &[k, f, h]).map_err(|cause| error(&cause))?;
    let gate_scale = Tensor::zeros(charges, Element::f32(), &[0, 0]).map_err(|cause| error(&cause))?;
    let up_scale = Tensor::zeros(charges, Element::f32(), &[0, 0]).map_err(|cause| error(&cause))?;
    let tensors = [
        normalized,
        routes,
        sources,
        expert_gate,
        expert_up,
        tier_gate,
        tier_up,
        gate_scale,
        up_scale,
    ];
    let mut graph = charges.device().native_graph();
    let mut ports = Vec::with_capacity(tensors.len());
    for tensor in &tensors {
        ports.push(graph.port(tensor.element(), &tensor.extents()).map_err(|cause| error(&cause))?);
    }
    let [
        normalized_port,
        routes_port,
        sources_port,
        expert_gate_port,
        expert_up_port,
        tier_gate_port,
        tier_up_port,
        gate_scale_port,
        up_scale_port,
    ] = &ports[..]
    else {
        unreachable!("nine ports");
    };
    let glu_limit = crate::operators::glu_limit(routes_port.tensor(), None);
    let rht = crate::operators::rht_mode(routes_port.tensor(), 0);
    let _product = graph
        .enqueue(
            kernel,
            routed_gate_up::WorkflowArgs {
                normalized: normalized_port.tensor().into(),
                routes: routes_port.tensor().into(),
                sources: sources_port.tensor().into(),
                expert_gate: expert_gate_port.tensor().into(),
                expert_up: expert_up_port.tensor().into(),
                tier_gate: tier_gate_port.tensor().into(),
                tier_up: tier_up_port.tensor().into(),
                activation: 0i32.into(),
                gate_scale: gate_scale_port.tensor().into(),
                up_scale: up_scale_port.tensor().into(),
                glu_limit: (&glu_limit).into(),
                rht: (&rht).into(),
            },
        )
        .map_err(|cause| error(&cause))?;
    let plan = graph.seal().map_err(|cause| error(&cause))?;
    let mut bindings = plan.bindings();
    for (port, tensor) in ports.iter().zip(&tensors) {
        bindings.set(charges, port, tensor).map_err(|cause| error(&cause))?;
    }
    plan.point(charges, bindings, GraphTiming::Device).map(Point::Graph).map_err(|cause| error(&cause))
}

/// The value `store` records measured at `key`, none while unrecorded. The
/// jobs that write these records ([`GraphMemory`], [`VolumeCosts`],
/// [`CpuCosts`]) store only measurements: one recorded unobtainable is a
/// store that is not theirs, an error.
fn measured(store: &dyn RecordStore<PointKey>, key: &PointKey, what: &str) -> Result<Option<f64>, ExecutorCostsError> {
    match store.load(key).map_err(|cause| failed(what)(&cause))? {
        Some(Record::Measured(timing)) => Ok(Some(timing.median)),
        Some(Record::Unobtainable { reason }) => Err(failed(what)(&format!("recorded unobtainable ({reason}), which no job writes"))),
        None => Ok(None),
    }
}

/// What an executor's recorded graphs hold (`seismic::GraphCost`), a
/// requested point (`PointRequest::GraphCost`): the job's own device
/// measures it on opening, and its terms are kept as records, each a number
/// of bytes, so a load opens nothing to plan.
pub struct GraphMemory;

impl GraphMemory {
    /// The terms `backend`'s cost holds.
    fn terms(backend: seismic::BackendName) -> &'static [&'static str] {
        match backend {
            seismic::BackendName::Cuda => &["graph", "launch", "granule"],
            seismic::BackendName::Vulkan => &["launch", "chunk"],
            seismic::BackendName::Cpu | seismic::BackendName::Metal => &[],
        }
    }

    fn key(identity: &seismic::Identity, term: &str) -> PointKey {
        PointKey {
            subject: seismic::PointSubject::executor(identity),
            kernels: Vec::new(),
            configuration: named(&[("graph_memory", 1)]),
            point: named(&[(term, 1)]),
        }
    }

    /// The cost on `executor` that `store` records, none where a term of it
    /// is unrecorded.
    pub fn stored(
        topology: &DeviceTopology,
        executor: &Executor,
        store: &dyn RecordStore<PointKey>,
    ) -> Result<Option<seismic::GraphCost>, ExecutorCostsError> {
        let identity = executor_identity(topology, executor)?;
        let backend = executor.backend();
        let values = Self::terms(backend)
            .iter()
            .map(|term| measured(store, &Self::key(&identity, term), "graph memory record"))
            .collect::<Result<Option<Vec<f64>>, _>>()?;
        let Some(values) = values else {
            return Ok(None);
        };
        let values = values.into_iter().map(|value| value as u64).collect::<Vec<_>>();
        Ok(Some(match (backend, values.as_slice()) {
            (seismic::BackendName::Cuda, &[graph, launch, granule]) => seismic::GraphCost::Pooled { graph, launch, granule },
            (seismic::BackendName::Vulkan, &[launch, chunk]) => seismic::GraphCost::Chunked { launch, chunk },
            (seismic::BackendName::Cpu | seismic::BackendName::Metal, &[]) => seismic::GraphCost::None,
            (backend, _) => unreachable!("{backend:?}'s graph memory holds its terms"),
        }))
    }

    /// Record what `device`, opened with its backend's measurement, holds.
    pub fn record(device: &Device, store: &dyn RecordStore<PointKey>) -> Result<(), ExecutorCostsError> {
        let identity = executor_identity(device.topology(), device.info())?;
        let values = match device.graph_cost() {
            seismic::GraphCost::Pooled { graph, launch, granule } => vec![graph, launch, granule],
            seismic::GraphCost::Chunked { launch, chunk } => vec![launch, chunk],
            seismic::GraphCost::None => Vec::new(),
        };
        let error = failed("graph memory record");
        for (term, value) in Self::terms(device.backend()).iter().zip(values) {
            let timing = Timing { median: value as f64, interval: None, samples: 1 };
            store.store(&Self::key(&identity, term), &Record::Measured(timing)).map_err(|cause| error(&cause))?;
        }
        Ok(())
    }
}

/// A volume's stored curve, or the rule before it's choice: the current
/// ([`Curve::SCHEMA`](seismic_io::Curve::SCHEMA)), or the one before it,
/// which a load reads as it was while the job probes the current one, so
/// no load waits on the probe or reads meanwhile at the pre-probe bounds (a
/// 32 MiB depth for hints, where the earlier choice held GB10's to 1 MiB).
#[derive(Clone, Debug, PartialEq)]
pub enum StoredVolume {
    Current(seismic_io::Curve),
    Earlier(seismic_io::EarlierChoice),
}

/// How a volume is read (`seismic_io::Curve`), a requested point
/// (`PointRequest::Volume`) keyed by the volume and its urgent request:
/// the job probes it, and a load adopts what the records hold, so no load
/// reads or evicts a file to time it. Each point of the curve is three
/// terms (its rate, spread and cores, keyed by its read size and window),
/// each lone time two (its seconds and their error, keyed by its read
/// size), each point of its range line three (keyed by its depth in
/// ranges).
pub struct VolumeCosts;

impl VolumeCosts {
    /// The urgent request a [`PointRequest::Volume`](super::PointRequest) names.
    pub fn urgent(urgent: &Option<(Vec<u64>, u64)>) -> Option<seismic_io::Urgent> {
        urgent.as_ref().map(|(parts, records)| seismic_io::Urgent { parts: parts.clone(), records: *records })
    }

    /// A term's key under `schema`, at `at` (its read size and window, as
    /// the term has them): the rule's ([`Curve::SCHEMA`](seismic_io::Curve::SCHEMA)
    /// or [`EarlierChoice::SCHEMA`](seismic_io::EarlierChoice::SCHEMA)).
    /// Keyed by the volume and normalized OS, independent of any GPU executor.
    fn key(topology: &DeviceTopology, file: &Path, urgent: Option<&seismic_io::Urgent>, schema: u64, term: &str, at: &[(&str, u64)]) -> Result<PointKey, ExecutorCostsError> {
        let volume = seismic::volume_identity(file).map_err(|cause| failed("volume identity")(&cause))?;
        let mut configuration = named(&[("schema", schema)]);
        if let Some(urgent) = urgent {
            configuration.insert("records".into(), urgent.records);
            configuration.extend(urgent.parts.iter().enumerate().map(|(part, &bytes)| (format!("part_{part}"), bytes)));
        }
        let mut point = named(&[(term, 1)]);
        point.extend(at.iter().map(|&(name, value)| (name.to_owned(), value)));
        Ok(PointKey { subject: seismic::PointSubject::volume(topology, volume), kernels: Vec::new(), configuration, point })
    }

    /// The curve `store` records of `file`'s volume, whole; else the rule
    /// before it's choice ([`StoredVolume`]); none until the job probed it.
    pub fn stored(
        topology: &DeviceTopology,
        _executor: &Executor,
        file: &Path,
        urgent: Option<&seismic_io::Urgent>,
        store: &dyn RecordStore<PointKey>,
    ) -> Result<Option<StoredVolume>, ExecutorCostsError> {
        let term = |schema: u64, term: &str, at: &[(&str, u64)]| measured(store, &Self::key(topology, file, urgent, schema, term, at)?, "volume record");
        let (grid, lone, depths) = seismic_io::Curve::grid(urgent);
        let schema = seismic_io::Curve::SCHEMA;
        let mut points = Vec::with_capacity(grid.len());
        for (read, window) in grid {
            let at = [("read", read), ("window", window)];
            let (Some(rate), Some(spread), Some(cores)) = (term(schema, "rate", &at)?, term(schema, "spread", &at)?, term(schema, "cores", &at)?) else {
                points.clear();
                break;
            };
            points.push(seismic_io::Point { read, window, rate, spread, cores });
        }
        let mut lones = Vec::with_capacity(lone.len());
        for read in lone {
            let at = [("read", read)];
            let (Some(seconds), Some(error)) = (term(schema, "lone", &at)?, term(schema, "lone_error", &at)?) else {
                points.clear();
                break;
            };
            lones.push(seismic_io::Lone { read, seconds, error });
        }
        // A range line ends at its first flat depth ("A volume's curve"):
        // its points are the depths stored before the first missing one.
        let mut ranges = Vec::with_capacity(depths.len());
        for depth in depths {
            let at = [("depth", depth)];
            let (Some(rate), Some(spread), Some(cores)) = (term(schema, "range_rate", &at)?, term(schema, "range_spread", &at)?, term(schema, "range_cores", &at)?) else {
                break;
            };
            ranges.push(seismic_io::Curve::range_point(urgent.expect("a range line is a request's"), depth, rate, spread, cores));
        }
        if urgent.is_some() && ranges.is_empty() {
            points.clear();
        }
        if !points.is_empty() {
            return Ok(Some(StoredVolume::Current(seismic_io::Curve { points, lone: lones, ranges })));
        }
        let schema = seismic_io::EarlierChoice::SCHEMA;
        let (window, demand, read, demand_read, cores) = (term(schema, "window", &[])?, term(schema, "demand", &[])?, term(schema, "read", &[])?, term(schema, "demand_read", &[])?, term(schema, "cores", &[])?);
        let (Some(window), Some(demand), Some(read), Some(demand_read), Some(cores)) = (window, demand, read, demand_read, cores) else {
            return Ok(None);
        };
        Ok(Some(StoredVolume::Earlier(seismic_io::EarlierChoice { window: window as u64, demand: demand as u64, read: read as u64, demand_read: demand_read as u64, cores })))
    }

    /// Probe `file`'s volume in the job, its curve stored.
    pub(super) fn measure(
        device: &Device,
        file: &Path,
        urgent: Option<&seismic_io::Urgent>,
        store: &dyn RecordStore<PointKey>,
    ) -> Result<(), ExecutorCostsError> {
        let error = failed("volume probe");
        let topology = device.topology();
        let source = magnitude_artifacts::FileSource::open(file).map_err(|cause| error(&cause))?;
        let curve = seismic_io::probe_volume(&source, urgent).map_err(|cause| error(&cause))?;
        let schema = seismic_io::Curve::SCHEMA;
        let points = curve.points.iter().flat_map(|point| {
            let at = vec![("read", point.read), ("window", point.window)];
            [("rate", point.rate), ("spread", point.spread), ("cores", point.cores)].map(|(term, value)| (term, at.clone(), value))
        });
        let lone = curve.lone.iter().flat_map(|lone| [("lone", lone.seconds), ("lone_error", lone.error)].map(|(term, value)| (term, vec![("read", lone.read)], value)));
        let ranges = curve.ranges.iter().flat_map(|point| {
            let at = vec![("depth", point.window / point.read)];
            [("range_rate", point.rate), ("range_spread", point.spread), ("range_cores", point.cores)].map(|(term, value)| (term, at.clone(), value))
        });
        for (term, at, value) in points.chain(lone).chain(ranges) {
            let timing = Timing { median: value, interval: None, samples: 1 };
            store.store(&Self::key(topology, file, urgent, schema, term, &at)?, &Record::Measured(timing)).map_err(|cause| error(&cause))?;
        }
        Ok(())
    }
}

/// The read line of the volume a directory lies on ([`ReadLine`]): a read
/// of `b` bytes takes `λ + b/D`. A figure of the measurement job, kept in the
/// record store keyed by the executor and the volume, of no model: the job
/// reads its own probe file there (`seismic_io::disk::StorageProbe`), so
/// every model the volume stores, loaded or not, is priced by one line. Two
/// points, each timed for its part of the job's time as every point is: a
/// full read, `FULL_DEPTH` readers each reading `FULL_READ` at once (its
/// seconds a byte, `1/D`), and a lone read of `LONE_READ` (`λ` what it takes
/// past its bytes at `D`, at least none).
pub struct StorageCosts;

/// Why there is no read line of a volume.
#[derive(Debug)]
pub enum StorageError {
    /// The volume's identity could not be read.
    Volume(String),
    /// The job has not measured `point` yet.
    Unrecorded { point: &'static str },
    /// The job recorded `point` unobtainable.
    Unobtainable { point: &'static str, reason: Reason },
    /// Its records make no line.
    Line(InvalidLine),
    Costs(ExecutorCostsError),
    Store(StoreError),
}

impl fmt::Display for StorageError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Volume(cause) => write!(formatter, "the model store's volume: {cause}"),
            Self::Unrecorded { point } => write!(formatter, "the model store's {point} read is not measured yet"),
            Self::Unobtainable { point, reason } => write!(formatter, "the model store's {point} read cannot be measured: {reason}"),
            Self::Line(invalid) => write!(formatter, "the model store's read line: {invalid}"),
            Self::Costs(error) => error.fmt(formatter),
            Self::Store(error) => write!(formatter, "the model store's read line record: {error}"),
        }
    }
}

impl std::error::Error for StorageError {}

impl From<ExecutorCostsError> for StorageError {
    fn from(error: ExecutorCostsError) -> Self {
        Self::Costs(error)
    }
}

impl From<StoreError> for StorageError {
    fn from(error: StoreError) -> Self {
        Self::Store(error)
    }
}

/// The storage line's two points.
const STORAGE_POINTS: [&str; 2] = ["full", "lone"];

impl StorageCosts {
    fn key(topology: &DeviceTopology, directory: &Path, point: &str) -> Result<PointKey, StorageError> {
        let volume = seismic::volume_identity(directory).map_err(|cause| StorageError::Volume(cause.to_string()))?;
        Ok(PointKey {
            subject: seismic::PointSubject::volume(topology, volume),
            kernels: Vec::new(),
            configuration: named(&[("storage", 3)]),
            point: named(&[(point, 1)]),
        })
    }

    /// The read line of `directory`'s volume that `store`'s records give,
    /// measuring nothing; why there is none.
    pub fn stored(
        topology: &DeviceTopology,
        _executor: &Executor,
        directory: &Path,
        store: &dyn RecordStore<PointKey>,
    ) -> Result<ReadLine, StorageError> {
        let [full, lone] = STORAGE_POINTS.map(|point| match store.load(&Self::key(topology, directory, point)?)? {
            Some(Record::Measured(timing)) => Ok(timing.median),
            Some(Record::Unobtainable { reason }) => Err(StorageError::Unobtainable { point, reason }),
            None => Err(StorageError::Unrecorded { point }),
        });
        let full_bytes = seismic_io::disk::FULL_DEPTH * seismic_io::disk::FULL_READ;
        let full_s = full?;
        tracing::debug!("storage[full] probe: bytes={full_bytes} median_s={full_s:.9}");
        let byte_seconds = full_s / full_bytes as f64;
        let latency = (lone? - seismic_io::disk::LONE_READ as f64 * byte_seconds).max(0.);
        ReadLine::new(latency, byte_seconds).map_err(StorageError::Line)
    }

    /// [`Self::stored`] in its [`Priced`] state, owning the mapping from an
    /// unrecorded point to [`PointRequest::Storage`].
    pub fn priced(
        topology: &DeviceTopology,
        executor: &Executor,
        directory: &Path,
        store: &dyn RecordStore<PointKey>,
    ) -> super::Priced<ReadLine> {
        match Self::stored(topology, executor, directory, store) {
            Ok(line) => super::Priced::Measured(line),
            Err(StorageError::Unrecorded { .. }) => {
                super::Priced::Pending(super::PendingPrices::standing(super::PointRequest::Storage {
                    directory: directory.to_path_buf(),
                }))
            }
            Err(error) => super::Priced::Unavailable(error.to_string()),
        }
    }

    /// Measure the line's points in the job (`walks`), the probe file opened
    /// (written first where it is not whole) by the first point taken.
    pub(super) fn measure(directory: &Path, walks: &mut Walks<'_, '_>) -> Result<(), StorageError> {
        let topology = walks.device().topology().clone();
        let probe = OnceCell::new();
        for point in STORAGE_POINTS {
            let probe = &probe;
            let key = Self::key(&topology, directory, point)?;
            let fresh = walks.time_host(key.clone(), move || {
                let probe = match probe.get() {
                    Some(probe) => probe,
                    None => {
                        let opened = seismic_io::disk::StorageProbe::open(directory)
                            .map_err(|cause| Unformed::Now(ExecutorCostsError::new(format!("the storage probe file: {cause}"))))?;
                        probe.get_or_init(|| opened)
                    }
                };
                Ok(StorageReads { probe, full: point == "full" })
            });
            if fresh && point == "full" {
                if let Ok(Some(Record::Measured(timing))) = walks.store().load(&key) {
                    let full_bytes = seismic_io::disk::FULL_DEPTH * seismic_io::disk::FULL_READ;
                    tracing::info!(
                        "storage[full] probe: bytes={full_bytes} median_s={:.9}",
                        timing.median
                    );
                }
            }
        }
        Ok(())
    }
}

/// Reads of a storage probe, one a pass: a full read, or a lone one.
struct StorageReads<'a> {
    probe: &'a seismic_io::disk::StorageProbe,
    full: bool,
}

impl Work for StorageReads<'_> {
    type Error = String;
    type Pending = Done;
    /// Storage holds no clock a gauge raises.
    type Clock = ();

    fn submit(&self, passes: usize) -> Result<Done, String> {
        let started = Instant::now();
        match self.full {
            true => self.probe.full(passes),
            false => self.probe.lone(passes),
        }
        .map_err(|error| error.to_string())?;
        Ok(Done(started.elapsed().as_secs_f64()))
    }

    fn calls_per_pass(&self) -> usize {
        1
    }

    /// Every read is past the host's file cache, at a random offset of a
    /// file far larger than one pass reads.
    fn submit_cold(&self, passes: usize) -> Result<Done, String> {
        self.submit(passes)
    }

    fn cold_calls_per_pass(&self) -> usize {
        1
    }

    fn clock(&self) -> Option<()> {
        None
    }

    fn gauge(&self) -> Result<Box<dyn Gauge<String>>, String> {
        Err("storage reads hold no clock to gauge".into())
    }
}

/// A layer's CPU site as its pool's lines depend on it (`CpuCosts`): its
/// record form and extents, nothing of a model's weights, so a site of any
/// model of this form reads the same lines. Every extent of a site derives
/// from it (`experts::SiteShape::of`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CpuForm {
    pub(crate) record: RecordTensors<RecordTensor>,
    pub(crate) choices: u64,
    pub(crate) experts: u64,
    /// The site's expansion function (`functions::activate`).
    pub(crate) function: i32,
    /// The site's expansion clamp (`functions::clamped_glu`'s `limit`).
    pub(crate) limit: Option<magnitude_family_contracts::GluLimit>,
    /// Per-expert output RMSNorm epsilon as F32 bits, when present.
    #[serde(default)]
    pub(crate) expert_output_norm: Option<u32>,
    /// Whether online `rht256` input-basis rotation is active.
    #[serde(default)]
    pub(crate) input_basis: bool,
    /// The site table's slots, and the choices of the decode form's widest
    /// launch it holds.
    pub(crate) flight: u64,
    pub(crate) widest: u64,
}

/// A CPU site's pool on this executor, a requested point: the workers it
/// sizes to and its lines there. Pool sizing and the lines are timed by the
/// job on records of the form, so no load times the CPU; a load opens its
/// pool at the stored workers, or the machine's widest, and its site stays
/// off (`SiteLines::Pending`) until the lines are stored.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CpuCosts {
    pub workers: usize,
    pub lines: magnitude_cost_model::CpuLines,
}

impl CpuForm {
    /// The site the measurement job reads a machine's CPU lines on, of no
    /// model: the reference convert's record (`ConvertForm::reference`), a
    /// decode row's 8 choices of a layer's 256 experts, expanding by the
    /// fused routed activation, a served load's steps in flight; none on a
    /// backend that streams nothing. A streamed estimate prices a sited
    /// miss's record at this form's lines scaled by its bytes
    /// ([`Self::lines_of`]).
    pub(crate) fn reference(backend: seismic::BackendName) -> Result<Option<Self>, ExecutorCostsError> {
        const CHOICES: u64 = 8;
        Ok(ConvertForm::reference(backend)?.map(|convert| Self {
            record: convert.record,
            choices: CHOICES,
            experts: 256,
            function: crate::operators::routed::FUSED_ACTIVATION,
            limit: None,
            expert_output_norm: None,
            input_basis: false,
            flight: crate::planning::FlightDepth::PIPELINED.steps(1),
            widest: CHOICES * magnitude_kernels::constants::VERIFY_ROWS,
        }))
    }

    /// `lines`, this form's site, for a record of `record_bytes` resident
    /// bytes and `record` tensors: scaled by the larger of the byte ratio
    /// (memory-bandwidth Roofline) and the per-quant-weighted element ratio
    /// (compute/dequantization Roofline via [`seismic::cpu::relative_element_time`],
    /// so formats slower per element than the reference `Q4_K` site are never
    /// optimistically priced at `Q4_K` speed), with the handshake preserved.
    pub(crate) fn lines_of_record(
        &self,
        lines: magnitude_cost_model::CpuLines,
        record_bytes: u64,
        record: &RecordTensors<RecordTensor>,
    ) -> Result<magnitude_cost_model::CpuLines, ExecutorCostsError> {
        let ref_element = self.record.up.resident.id();
        let weighted_elements: f64 = record
            .iter()
            .map(|(_, tensor)| {
                let elems = tensor.matrix[0].saturating_mul(tensor.matrix[1]) as f64;
                elems * seismic::cpu::relative_element_time(tensor.resident.id(), ref_element)
            })
            .sum();
        self.lines_of_weighted(lines, record_bytes, weighted_elements)
    }

    fn lines_of_weighted(
        &self,
        lines: magnitude_cost_model::CpuLines,
        record_bytes: u64,
        weighted_elements: f64,
    ) -> Result<magnitude_cost_model::CpuLines, ExecutorCostsError> {
        use magnitude_cost_model::{Nanoseconds, RowCost};
        let bytes = self
            .record
            .iter()
            .map(|(_, tensor)| tensor.record_bytes())
            .sum::<Result<u64, _>>()
            .map_err(|cause| failed("the reference site form")(&cause))?;
        let elements: u64 = self
            .record
            .iter()
            .map(|(_, tensor)| tensor.matrix[0].saturating_mul(tensor.matrix[1]))
            .sum();
        let byte_ratio = record_bytes as f64 / bytes as f64;
        let compute_ratio = if elements > 0 && weighted_elements > 0.0 {
            weighted_elements / elements as f64
        } else {
            0.0
        };
        let ratio = byte_ratio.max(compute_ratio);
        let scale = |line: Nanoseconds| Nanoseconds::of(line.get() * 1e-9 * ratio).map_err(|cause| failed("a sited record's line")(&cause));
        let row = match lines.expert.row {
            RowCost::Measured(row) => RowCost::Measured(scale(row)?),
            RowCost::AtMost(row) => RowCost::AtMost(scale(row)?),
        };
        Ok(magnitude_cost_model::CpuLines { expert: magnitude_cost_model::RowLine { one: scale(lines.expert.one)?, row }, handshake: lines.handshake })
    }

    /// The form of a site over `binding`, expanding as `form`.
    pub(crate) fn of(binding: &BankBinding, form: crate::native::SiteForm) -> Self {
        Self {
            record: binding.record,
            choices: binding.selected,
            experts: binding.experts,
            function: form.function,
            limit: form.limit,
            expert_output_norm: form.expert_output_norm,
            input_basis: form.input_basis,
            flight: binding.words.site().slots(),
            widest: binding.words.choices,
        }
    }

    fn key(&self, topology: &DeviceTopology, term: &str) -> PointKey {
        let mut configuration = named(&[
            ("cpu_site", 1),
            ("rows", magnitude_kernels::constants::VERIFY_ROWS),
            ("choices", self.choices),
            ("experts", self.experts),
            ("hidden", self.record.down.matrix[0]),
            ("features", self.record.up.matrix[0]),
            ("function", u64::from(self.function as u32)),
            ("flight", self.flight),
            ("widest", self.widest),
            ("threads", topology.host().processors.quota().get() as u64),
        ]);
        configuration.insert(format!("tier_{:?}", seismic::cpu::Tier::detected()), 1);
        configuration.insert(format!("cpu_lib_{}", seismic::cpu::VERSION), 1);
        // A clamped site's limit as its word; an unclamped site's key is
        // the one it had before sites clamped.
        if self.limit.is_some() {
            configuration.insert("limit".to_owned(), crate::operators::glu_limit_word(self.limit));
        }
        if let Some(eps) = self.expert_output_norm {
            configuration.insert("expert_output_norm".to_owned(), u64::from(eps));
        }
        if self.input_basis {
            configuration.insert("input_basis".to_owned(), 1);
        }
        for (name, tensor) in self.record.iter() {
            configuration.insert(format!("{name:?}_{}_n", tensor.resident.name()), tensor.matrix[0]);
            configuration.insert(format!("{name:?}_{}_k", tensor.resident.name()), tensor.matrix[1]);
        }
        PointKey {
            subject: seismic::PointSubject::host(topology),
            kernels: Vec::new(),
            configuration,
            point: named(&[(term, 1)]),
        }
    }
}

impl CpuCosts {
    /// What `store` records of `form`'s site on `topology`'s host; none until
    /// the job measured it.
    pub(super) fn stored(
        topology: &DeviceTopology,
        _executor: &Executor,
        form: &CpuForm,
        store: &dyn RecordStore<PointKey>,
    ) -> Result<Option<Self>, ExecutorCostsError> {
        use magnitude_cost_model::{CpuLines, Nanoseconds, RowCost, RowLine};
        let error = failed("CPU site record");
        let term = |term: &str| measured(store, &form.key(topology, term), "CPU site record");
        let (workers, one, handshake) = (term("workers")?, term("one")?, term("handshake")?);
        let (exact, at_most) = (term("row")?, term("row_at_most")?);
        let (Some(workers), Some(one), Some(handshake)) = (workers, one, handshake) else {
            return Ok(None);
        };
        let ns = |value: f64| Nanoseconds::of(value).map_err(|cause| error(&cause));
        let row = match (exact, at_most) {
            (Some(row), _) => RowCost::Measured(ns(row)?),
            (None, Some(row)) => RowCost::AtMost(ns(row)?),
            (None, None) => return Ok(None),
        };
        let lines = CpuLines { expert: RowLine { one: ns(one)?, row }, handshake: ns(handshake)? };
        Ok(Some(Self { workers: workers as usize, lines }))
    }

    /// [`Self::stored`] in its [`Priced`] state, owning the mapping from an
    /// unrecorded site to [`PointRequest::CpuSite`].
    pub(super) fn priced(
        topology: &DeviceTopology,
        executor: &Executor,
        form: &CpuForm,
        store: &dyn RecordStore<PointKey>,
    ) -> super::Priced<Self> {
        match Self::stored(topology, executor, form, store) {
            Ok(Some(costs)) => super::Priced::Measured(costs),
            Ok(None) => super::Priced::Pending(super::PendingPrices::standing(super::PointRequest::CpuSite(form.clone()))),
            Err(error) => super::Priced::Unavailable(error.to_string()),
        }
    }

    /// Size `form`'s pool and measure its lines in the job, stored.
    pub(super) fn measure(charges: &seismic::Charges, form: &CpuForm, store: &dyn RecordStore<PointKey>) -> Result<(), ExecutorCostsError> {
        use magnitude_cost_model::RowCost;
        let error = failed("CPU site");
        let topology = charges.device().topology().clone();
        let (workers, lines) = crate::experts::measure_cpu_site(charges, form).map_err(|cause| error(&cause))?;
        let seconds = |nanoseconds: f64| nanoseconds * 1e-9;
        let (row, row_term) = match lines.expert.row {
            RowCost::Measured(row) => (row, "row"),
            RowCost::AtMost(row) => (row, "row_at_most"),
        };
        let terms = [
            ("workers", workers as f64),
            ("one", seconds(lines.expert.one.get())),
            ("handshake", seconds(lines.handshake.get())),
            (row_term, seconds(row.get())),
        ];
        for (term, value) in terms {
            let timing = Timing { median: value, interval: None, samples: 1 };
            store.store(&form.key(&topology, term), &Record::Measured(timing)).map_err(|cause| error(&cause))?;
        }
        Ok(())
    }
}

/// Why the host memory's read line could not be had.
#[derive(Clone, Debug, PartialEq)]
pub enum MemoryError {
    Executor(ExecutorCostsError),
    Store(StoreError),
    Unobtainable { bytes: u64, reason: Reason },
    /// A sweep no record holds: the job has not measured it yet.
    Unrecorded { bytes: u64 },
    /// Sweeping the span took no longer than sweeping none: `(bytes,
    /// seconds)` each.
    Flat { points: [(u64, f64); 2] },
}

impl fmt::Display for MemoryError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Executor(error) => write!(formatter, "{error}"),
            Self::Store(error) => write!(formatter, "a host memory record: {error}"),
            Self::Unobtainable { bytes, reason } => {
                write!(formatter, "a sweep of {bytes} bytes of host memory is unobtainable: {reason}")
            }
            Self::Unrecorded { bytes } => write!(formatter, "no record of a sweep of {bytes} bytes of host memory"),
            Self::Flat { points } => write!(formatter, "host memory sweeps of {points:?} (bytes, seconds) rise with no bytes"),
        }
    }
}

impl std::error::Error for MemoryError {}

impl From<ExecutorCostsError> for MemoryError {
    fn from(error: ExecutorCostsError) -> Self {
        Self::Executor(error)
    }
}

impl From<StoreError> for MemoryError {
    fn from(error: StoreError) -> Self {
        Self::Store(error)
    }
}

/// Sweeps of host memory, one a pass: `readers` threads started together,
/// each reading its contiguous share of `words` once, then joined.
pub(super) struct Sweeps<'a> {
    pub(super) words: &'a [u64],
    pub(super) readers: usize,
}

impl Sweeps<'_> {
    /// Reader `reader` of `readers`' contiguous share of `length` words.
    fn share(length: usize, readers: usize, reader: usize) -> std::ops::Range<usize> {
        reader * length / readers..(reader + 1) * length / readers
    }

    /// `length` words each reader of `readers` writes its own share of, so
    /// the pages spread across the nodes the writers run on (a single writer
    /// places every page on its one node: 29 GB/s read on a machine whose
    /// memory streams 72 to all its cores). The threads are not pinned, so
    /// a reader need not read the pages its writer wrote.
    pub(super) fn written(length: usize, readers: usize) -> Vec<u64> {
        let mut words = vec![0u64; length];
        std::thread::scope(|scope| {
            let mut rest = words.as_mut_slice();
            for reader in 0..readers {
                let range = Self::share(length, readers, reader);
                let (share, after) = rest.split_at_mut(range.len());
                rest = after;
                seismic::threads::spawn_scoped(scope, "measurement-writer", move || share.iter_mut().zip(range).for_each(|(word, index)| *word = index as u64))
                    .expect("invariant violated: the host starts a thread");
            }
        });
        words
    }

    fn sweep(&self) {
        let length = self.words.len();
        std::thread::scope(|scope| {
            for reader in 0..self.readers {
                let share = &self.words[Self::share(length, self.readers, reader)];
                seismic::threads::spawn_scoped(scope, "measurement-reader", move || std::hint::black_box(share.iter().fold(0u64, |sum, &word| sum.wrapping_add(word))))
                    .expect("invariant violated: the host starts a thread");
            }
        });
    }
}

impl Work for Sweeps<'_> {
    type Error = String;
    type Pending = Done;
    /// Host memory holds no clock a gauge raises.
    type Clock = ();

    fn submit(&self, passes: usize) -> Result<Done, String> {
        let started = Instant::now();
        for _ in 0..passes {
            self.sweep();
        }
        Ok(Done(started.elapsed().as_secs_f64()))
    }

    fn calls_per_pass(&self) -> usize {
        1
    }

    /// The span lies beyond every cache: every pass reads it from memory.
    fn submit_cold(&self, passes: usize) -> Result<Done, String> {
        self.submit(passes)
    }

    fn cold_calls_per_pass(&self) -> usize {
        1
    }

    fn clock(&self) -> Option<()> {
        None
    }

    fn gauge(&self) -> Result<Box<dyn Gauge<String>>, String> {
        Err("host memory sweeps hold no clock to gauge".into())
    }
}

/// The host memory's read line: host RAM read by every CPU the process may
/// run on at once, each thread a contiguous share of a span
/// [`CACHE_MULTIPLE`](super::executor_costs::CACHE_MULTIPLE) times the
/// largest cache that can serve host memory
/// ([`super::executor_costs::host_cache`]), so under the sweeps' cyclic
/// access its bytes come from memory, as a rotation's do. Sweeps of none and
/// of the whole span are timed by the measurement job and kept in the
/// record store, so the line is measured once per executor and reader
/// count; the slope through them is a byte's seconds,
/// starting and joining the readers its fixed cost, apart.
#[derive(Clone, Debug, PartialEq)]
pub struct MemoryCosts {
    pub byte_seconds: f64,
}

impl MemoryCosts {
    /// The host memory's default reader count on `topology`: the process's
    /// discovered CPU quota (`topology.host().processors.quota()`), rather
    /// than live `available_parallelism()` which a serving CPU-site placement
    /// (`seismic::place_process`) narrows on Linux.
    pub fn readers(topology: &DeviceTopology) -> u64 {
        topology.host().processors.quota().get() as u64
    }

    /// The span a sweep reads on `topology`'s host: [`CACHE_MULTIPLE`] times
    /// the largest cache that can serve host memory.
    pub(super) fn span(topology: &DeviceTopology) -> u64 {
        super::executor_costs::CACHE_MULTIPLE * super::executor_costs::host_cache(topology)
    }

    /// The key of a sweep of `bytes` by `readers` threads on `topology`'s
    /// host, of a span `span`, independent of any GPU executor.
    fn key(topology: &DeviceTopology, readers: u64, span: u64, bytes: u64) -> PointKey {
        PointKey {
            subject: seismic::PointSubject::host(topology),
            kernels: Vec::new(),
            configuration: named(&[("host_memory", 1), ("readers", readers), ("span", span)]),
            point: named(&[("bytes", bytes)]),
        }
    }

    /// The host memory's read line with `readers` reading at once (a load's
    /// CPUs, `std::thread::available_parallelism` in its process) that
    /// `store`'s records give, measuring nothing; why there is none.
    pub fn stored(
        topology: &DeviceTopology,
        _executor: &Executor,
        readers: u64,
        store: &dyn RecordStore<PointKey>,
    ) -> Result<Self, MemoryError> {
        let span = Self::span(topology);
        let [none, all] = [0, span].map(|bytes| {
            let key = Self::key(topology, readers, span, bytes);
            let timing = match store.load(&key)? {
                Some(Record::Measured(timing)) => timing,
                Some(Record::Unobtainable { reason }) => return Err(MemoryError::Unobtainable { bytes, reason }),
                None => return Err(MemoryError::Unrecorded { bytes }),
            };
            Ok((bytes, timing.median))
        });
        let medians = [none?, all?];
        let byte_seconds = rising(medians).ok_or(MemoryError::Flat { points: medians })?.slope();
        Ok(Self { byte_seconds })
    }

    /// [`Self::stored`] in its [`Priced`] state, owning the mapping from an
    /// unrecorded point to [`PointRequest::HostMemory`].
    pub fn priced(
        topology: &DeviceTopology,
        executor: &Executor,
        readers: u64,
        store: &dyn RecordStore<PointKey>,
    ) -> super::Priced<Self> {
        match Self::stored(topology, executor, readers, store) {
            Ok(costs) => super::Priced::Measured(costs),
            Err(MemoryError::Unrecorded { .. } | MemoryError::Flat { .. }) => {
                super::Priced::Pending(super::PendingPrices::standing(super::PointRequest::HostMemory { readers }))
            }
            Err(error) => super::Priced::Unavailable(error.to_string()),
        }
    }

    /// Measure the line's sweeps by `readers` threads in the measurement job
    /// (`walks`), every page of the span written once before it is timed,
    /// in `readers` shares ([`Sweeps::written`]; an untouched page reads as
    /// the one zero page).
    pub(super) fn measure(readers: u64, walks: &mut Walks<'_, '_>) {
        walks.bounded();
        let topology = walks.device().topology().clone();
        let executor = walks.device().info().clone();
        let store = walks.store();
        let remeasuring = matches!(Self::stored(&topology, &executor, readers, store), Err(MemoryError::Flat { .. }));
        let remeasure = Remeasure(store);
        let target: &dyn RecordStore<PointKey> = if remeasuring { &remeasure } else { store };
        let span = Self::span(&topology);
        let words = OnceCell::new();
        let mut all_measured = true;
        let mut last_key = None;
        for bytes in [0, span] {
            let words = &words;
            let key = Self::key(&topology, readers, span, bytes);
            last_key = Some(key.clone());
            all_measured &= walks.time_host_in(key, target, move || {
                let readers = usize::try_from(readers).map_err(|_| Unformed::Never(ExecutorCostsError::new(format!("{readers} readers exceed the host"))))?;
                let words = words.get_or_init(|| Sweeps::written((span / 8) as usize, readers));
                Ok(Sweeps { words: &words[..(bytes / 8) as usize], readers })
            });
        }
        if remeasuring && all_measured {
            if let Err(error @ MemoryError::Flat { .. }) = Self::stored(&topology, &executor, readers, store) {
                if let Some(key) = last_key {
                    let _ = store.store(&key, &Record::Unobtainable { reason: Reason::new(error.to_string()) });
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic::measure::{Attempt, Measure, Outcome, Stop};

    /// A reference record's seconds price its stored bytes.
    /// A sited record's CPU lines are the reference site's in proportion to
    /// the bytes it reads, its handshake as the reference measured it.
    #[test]
    fn a_sited_record_reads_at_the_reference_site_by_its_bytes() {
        use magnitude_cost_model::{CpuLines, Nanoseconds, RowCost, RowLine};
        let form = CpuForm::reference(seismic::BackendName::Cuda).unwrap().unwrap();
        let bytes = form.record.iter().map(|(_, tensor)| tensor.record_bytes().unwrap()).sum::<u64>();
        let ns = |value: f64| Nanoseconds::of(value * 1e-9).unwrap();
        let lines = CpuLines { expert: RowLine { one: ns(100_000.), row: RowCost::Measured(ns(10_000.)) }, handshake: ns(30_000.) };
        assert_eq!(form.lines_of_weighted(lines, bytes, 0.0).unwrap(), lines);
        let twice = CpuLines { expert: RowLine { one: ns(200_000.), row: RowCost::Measured(ns(20_000.)) }, handshake: ns(30_000.) };
        assert_eq!(form.lines_of_weighted(lines, 2 * bytes, 0.0).unwrap(), twice);
        let ref_elems: u64 = form.record.iter().map(|(_, t)| t.matrix[0] * t.matrix[1]).sum();
        assert_eq!(form.lines_of_weighted(lines, bytes / 2, ref_elems as f64).unwrap(), lines);
        // Same-representation record preserves exact lines; a 2× slower compute-weighted
        // element count scales the site time by 2× even when record_bytes is smaller.
        assert_eq!(form.lines_of_record(lines, bytes, &form.record).unwrap(), lines);
        assert_eq!(form.lines_of_weighted(lines, bytes / 2, 2.0 * ref_elems as f64).unwrap(), twice);
    }

    /// A sweep's words are the span's, each written by the reader whose
    /// share it is: the shares tile the span in order whatever the reader
    /// count, so every word holds its index.
    #[test]
    fn written_words_are_the_spans_in_the_readers_shares() {
        for (length, readers) in [(1000, 1), (1001, 7), (3, 8), (0, 4)] {
            let shares = (0..readers).map(|reader| Sweeps::share(length, readers, reader)).collect::<Vec<_>>();
            assert_eq!(shares.first().map_or(0, |share| share.start), 0);
            assert!(shares.windows(2).all(|pair| pair[0].end == pair[1].start));
            assert_eq!(shares.last().map_or(0, |share| share.end), length);
            assert_eq!(Sweeps::written(length, readers), (0..length as u64).collect::<Vec<_>>());
        }
    }

    /// The transfer queue keeps a batch running and enough behind it to
    /// cover a batch's latency at its rate: a record of 3 MB at 12 GB/s
    /// (250 µs) behind a latency of 90 µs keeps two in flight, one whose
    /// transfer hides less than its latency more.
    #[test]
    fn the_transfer_queues_depth_covers_its_latency() {
        let costs = |latency: f64| TierCopyCosts { blocks: 2, whole_seconds: 1e-3, stall_share: 0., transfer: ReadLine::new(latency, 1. / 12e9).unwrap(), back: ReadLine::new(latency, 1. / 12e9).unwrap(), concurrent_host_byte_seconds: None, concurrent_dma_byte_seconds: None, routed_zerocopy_byte_seconds: None };
        assert_eq!(costs(90e-6).depth(3_000_000), 2);
        assert_eq!(costs(0.).depth(3_000_000), 2, "always keeps at least one queued behind the running transfer");
        assert_eq!(costs(300e-6).depth(3_000_000), 3);
    }

    #[test]
    fn the_reference_convert_prices_a_stored_byte() {
        assert_eq!(ConvertForm::reference(seismic::BackendName::Cpu).unwrap(), None, "the CPU streams nothing");
        let form = ConvertForm::reference(seismic::BackendName::Cuda).unwrap().unwrap();
        // Three matrices of 512 x 2048 Q4_K weights, half a byte each and
        // its blocks' scales.
        let bytes = 1. / form.stored_byte_seconds(1.).unwrap();
        assert!((3. * 512. * 1024.) < bytes && bytes < (3. * 512. * 2048.), "{bytes}");
    }
    use seismic::Measurer;

    /// What a job's device holds per graph is what a load then reads, with
    /// nothing opened; nothing recorded reads as none.
    #[test]
    fn a_graph_cost_recorded_is_read_as_it_was_measured() {
        let catalog = seismic::Devices::discover(&[]).unwrap();
        let topology = catalog.topology();
        let available = topology.executors().iter().filter(|info| matches!(info.availability(), seismic::Availability::Available));
        for info in available {
            let device = crate::test_support::open(&catalog, info.id()).unwrap_or_else(|error| panic!("an available executor opens: {error}"));
            let store = seismic::measure::HeldStore::default();
            let unrecorded = GraphMemory::stored(device.topology(), device.info(), &store).unwrap();
            GraphMemory::record(&device, &store).unwrap();
            let recorded = GraphMemory::stored(device.topology(), device.info(), &store).unwrap();
            assert_eq!(recorded, Some(device.graph_cost()));
            assert!(matches!(unrecorded, None | Some(seismic::GraphCost::None)), "{unrecorded:?}");
        }
    }

    /// A tier copy's points give the link's peak, what a discrete prefill's
    /// bar prices its copies by: a copy from pinned host memory on every
    /// block, near the link's own rate, far above a route's kernel rate. A
    /// CUDA or Vulkan host's measurement, run on one by name with `--ignored`.
    #[test]
    #[ignore]
    fn a_tier_copy_reads_the_links_ceiling() {
        let devices = seismic::Devices::discover(&[]).expect("devices are discovered");
        let backends = [seismic::BackendName::Cuda, seismic::BackendName::Vulkan]
            .into_iter()
            .filter(|&backend| crate::test_support::available(&devices, backend))
            .collect::<Vec<_>>();
        assert!(!backends.is_empty(), "the host has a CUDA or Vulkan executor");
        for backend in backends {
            let device = crate::test_support::open_backend(&devices, backend)
                .unwrap_or_else(|error| panic!("an available {backend:?} executor opens: {error}"));
            let store = seismic::measure::HeldStore::default();
            let mut measurer = Measurer::new(crate::SEARCH_SETTINGS.error_rate, crate::MIN_SAMPLE_SECONDS);
            let deadline = super::super::requests::JobDeadlines::new(std::time::Instant::now(), std::time::Duration::from_secs(30));
            let requests = super::super::Outstanding { standing: Vec::new(), loads: vec![super::super::requests::PointRequest::TierCopy] };
            super::super::requests::measure(&mut measurer, &seismic::Charges::tally(&device), &store, &requests, deadline, &mut |_| Attempt::Proceed, &mut |_, _| ()).unwrap();
            let costs = TierCopyCosts::stored(device.topology(), device.info(), &store).unwrap();
            let rate = 1. / costs.link_byte_seconds();
            eprintln!("{backend:?}: link ceiling {:.2} GB/s on {} blocks, a copy stalls {:.0}% of the work beside it", rate / 1e9, costs.blocks, costs.stall_share * 100.);
            assert!(rate > 5e9, "{backend:?}: {rate} bytes a second");
        }
    }

    /// A site's pool and lines measured at a form of no model are read as
    /// measured; none stands before they are.
    #[test]
    fn a_cpu_sites_points_are_read_as_measured() {
        let device = crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), seismic::BackendName::Cpu).unwrap();
        let tensor = |matrix| RecordTensor { source: Element::f32(), resident: Element::f32(), matrix };
        let form = CpuForm {
            record: RecordTensors { gate: None, up: tensor([32, 64]), down: tensor([64, 32]) },
            choices: 4,
            experts: 16,
            function: 0,
            limit: None,
            expert_output_norm: None,
            input_basis: false,
            flight: 4,
            widest: 4 * magnitude_kernels::constants::VERIFY_ROWS,
        };
        let store = seismic::measure::HeldStore::default();
        assert_eq!(CpuCosts::stored(device.topology(), device.info(), &form, &store).unwrap(), None);
        CpuCosts::measure(&seismic::Charges::tally(&device), &form, &store).unwrap();
        let stored = CpuCosts::stored(device.topology(), device.info(), &form, &store).unwrap().expect("stored");
        assert!(stored.workers > 0 && stored.lines.expert.one.get() > 0., "{stored:?}");
    }

    /// A window's demand reads are the difference of its ends' sums, and
    /// merge back to them.
    #[test]
    fn demand_reads_count_by_window() {
        let mut reads = RequestReads::default();
        reads.add(1_000, 1e-3);
        let first = reads;
        reads.add(1_000, 1e-6);
        let window = reads.since(&first);
        assert_eq!(window.requests, 1);
        assert_eq!(window.bytes, 1_000.);
        assert!((window.seconds - 1e-6).abs() < 1e-18, "{}", window.seconds);
        let merged = window.merge(&first);
        assert_eq!(merged.requests, 2);
        assert_eq!(merged.bytes, 2_000.);
        assert!((merged.seconds - (1e-3 + 1e-6)).abs() < 1e-18, "{}", merged.seconds);
    }

    /// `routed_copy`'s device time at a prompt group's seed shape (Q4_K
    /// records of 589,824 bytes, copied as bytes): the seed copy of 256
    /// records into 512, each side the device's own memory or reserved
    /// device storage (a lent scratch's, the bank's records'), at a list for another step
    /// (copying nothing) and at 1, 16 and every entry, the list host-shared
    /// as the bank holds it, the copy on the grid `routed_list_grid` writes
    /// of its list, reading the list it stages, as a step launches it. It
    /// prints them. A CUDA host's profile, run on one by name with
    /// `--ignored`.
    #[test]
    #[ignore]
    fn the_seed_copy_at_a_prompt_groups_shape() {
        use magnitude_kernels::{routed_copy, routed_list_grid};
        let device = crate::test_support::open_backend(&seismic::Devices::discover(&[]).expect("devices are discovered"), seismic::BackendName::Cuda)
            .expect("a CUDA device opens");
        let byte = Element::bool();
        let per = 589_824u64;
        let formation = Formation::new(routed_copy::native_entry_with(routed_copy::Elements { U: byte }), &[]);
        let copy = formation.form(&device, None).unwrap();
        let grid_formation = Formation::new(routed_list_grid::native_entry(), &[]);
        let list_grid = grid_formation.form(&device, None).unwrap();
        let identity = executor_identity(device.topology(), device.info()).unwrap();
        let error_rate = crate::SEARCH_SETTINGS.error_rate;
        let how = Measure { stop: Stop::Resolved { error_rate }, min_sample_seconds: crate::MIN_SAMPLE_SECONDS };
        let step_words = magnitude_kernels::step_words(1, 0).iter().flat_map(|word| word.to_le_bytes()).collect::<Vec<_>>();
        let charges = seismic::Charges::tally(&device);
        let step = Tensor::from_host(&charges, Element::i32(), &[constants::STEP_WORDS], &step_words).unwrap();
        let (sources, destinations) = (256u64, 512u64);
        // Each side either the device's own memory or pooled as the bank's
        // records are.
        let tensor = |pooled: bool, records: u64| match pooled {
            true => {
                let contract = crate::planning::BankTier::Bank.contract_on(&device);
                let pooled = crate::experts::pooled_records(&charges, contract, byte, &[1, per], records, records).unwrap();
                (pooled.records.clone(), Some(pooled))
            }
            false => (Tensor::zeros(&charges, byte, &[records, 1, per]).unwrap(), None),
        };
        for (source_pooled, destination_pooled) in [(false, true), (false, false), (true, false), (true, true)] {
            let (source, _source_store) = tensor(source_pooled, sources);
            let (destination, _destination_store) = tensor(destination_pooled, destinations);
            let placed = |pooled: bool| if pooled { "pooled" } else { "device" };
            for (copied, sequence) in [(0u64, 0), (1, 1), (16, 1), (sources, 1)] {
                let words = magnitude_kernels::constants::LIST_ENTRY(sources);
                let mut list = vec![0i32; words as usize];
                list[constants::LIST_SEQUENCE as usize] = sequence;
                list[constants::LIST_COUNT as usize] = copied.max(1) as i32;
                for entry in 0..copied.max(1) {
                    let at = magnitude_kernels::constants::LIST_ENTRY(entry) as usize;
                    list[at + constants::LIST_FROM as usize] = entry as i32;
                    list[at + constants::LIST_TO as usize] = entry as i32;
                }
                let list_tensor = Tensor::shared(&charges, Element::i32(), &[words]).unwrap();
                let bytes = list.iter().flat_map(|word| word.to_le_bytes()).collect::<Vec<_>>();
                // SAFETY: no device work uses the list yet.
                unsafe { list_tensor.write_shared(0, &bytes).unwrap() };
                let point = || {
                    let mut graph = device.native_graph();
                    let port = |graph: &mut seismic::NativeGraph, element, extents: &[u64]| graph.port(element, extents);
                    let source_port = port(&mut graph, byte, &[sources, 1, per]).map_err(|cause| Unformed::Now(cause.to_string()))?;
                    let list_port = port(&mut graph, Element::i32(), &[words]).map_err(|cause| Unformed::Now(cause.to_string()))?;
                    let step_port = port(&mut graph, Element::i32(), &[constants::STEP_WORDS]).map_err(|cause| Unformed::Now(cause.to_string()))?;
                    let mut destination_port =
                        port(&mut graph, byte, &[destinations, 1, per]).map_err(|cause| Unformed::Now(cause.to_string()))?;
                    let mut grid_port = port(&mut graph, Element::i32(), &[3]).map_err(|cause| Unformed::Now(cause.to_string()))?;
                    let mut staged_port = port(&mut graph, Element::i32(), &[words]).map_err(|cause| Unformed::Now(cause.to_string()))?;
                    graph
                        .enqueue(
                            &list_grid,
                            routed_list_grid::WorkflowArgs {
                                list: list_port.tensor().into(),
                                step: step_port.tensor().into(),
                                grid: grid_port.tensor_mut().into(),
                                staged: staged_port.tensor_mut().into(),
                            },
                        )
                        .map_err(|cause| Unformed::Now(cause.to_string()))?;
                    graph
                        .enqueue(
                            &copy,
                            routed_copy::WorkflowArgs {
                                source: source_port.tensor().into(),
                                list: staged_port.tensor().into(),
                                step: step_port.tensor().into(),
                                destination: destination_port.tensor_mut().into(),
                                grid: grid_port.tensor().into(),
                            },
                        )
                        .map_err(|cause| Unformed::Now(cause.to_string()))?;
                    let plan = graph.seal().map_err(|cause| Unformed::Now(cause.to_string()))?;
                    let mut bindings = plan.bindings();
                    // A seed copy's blocks, the grid's first word, which
                    // its host writes (`ExpertBank::open`).
                    let blocks = (magnitude_kernels::LIST_BLOCKS as i32).to_le_bytes().into_iter().chain([0; 8]).collect::<Vec<_>>();
                    let grid = Tensor::from_host(&charges, Element::i32(), &[3], &blocks).map_err(|cause| Unformed::Now(cause.to_string()))?;
                    let staged = Tensor::zeros(&charges, Element::i32(), &[words]).map_err(|cause| Unformed::Now(cause.to_string()))?;
                    for (port, tensor) in [
                        (&source_port, &source),
                        (&list_port, &list_tensor),
                        (&step_port, &step),
                        (&destination_port, &destination),
                        (&grid_port, &grid),
                        (&staged_port, &staged),
                    ] {
                        bindings.set(&charges, port, tensor).map_err(|cause| Unformed::Now(cause.to_string()))?;
                    }
                    plan.point(&charges, bindings, GraphTiming::Device).map(Point::Graph).map_err(|cause| Unformed::Now(cause.to_string()))
                };
                let tensor_ops = device.info().forms_tensor_operations();
                let key = PointKey {
                    subject: seismic::PointSubject::executor(&identity),
                    kernels: vec![
                        grid_formation.identity(device.backend(), tensor_ops).unwrap(),
                        formation.identity(device.backend(), tensor_ops).unwrap(),
                    ],
                    configuration: named(&[("S", sources), ("D", destinations)]),
                    point: named(&[("copied", copied)]),
                };
                let store = seismic::measure::HeldStore::default();
                let mut measurer = Measurer::new(error_rate, crate::MIN_SAMPLE_SECONDS);
                let median = match measurer
                    .measure_all(vec![(key, point)], &how, seismic::measure::Deadline::new(None), &store, &mut |_| Attempt::Proceed)
                    .pop()
                {
                    Some((_, Outcome::Measured(timing))) => timing.median,
                    outcome => panic!("the copy was not measured: {outcome:?}"),
                };
                eprintln!(
                    "seed copy, {} {sources} -> {} {destinations}, {copied} records: {:.1} µs, {:.1} µs a record, {:.2} GB/s",
                    placed(source_pooled),
                    placed(destination_pooled),
                    median * 1e6,
                    if copied > 0 { median * 1e6 / copied as f64 } else { 0. },
                    copied as f64 * per as f64 / median / 1e9,
                );
            }
        }
    }

    /// The landing launch is measured as the measurement job builds it, on
    /// every native backend the run selects with an available executor: its
    /// graph is valid (the launch parks, its park bound answered) and its
    /// convert rises with the records landed.
    #[test]
    fn the_reference_convert_is_measured_on_every_native_backend() {
        let devices = seismic::Devices::discover(&[]).unwrap();
        let available = [seismic::BackendName::Metal, seismic::BackendName::Cuda, seismic::BackendName::Vulkan]
            .into_iter()
            .filter(|&backend| crate::test_support::available(&devices, backend))
            .collect::<Vec<_>>();
        if available.is_empty() {
            return;
        }
        for &backend in &available {
            let device = crate::test_support::open_backend(&devices, backend)
                .unwrap_or_else(|error| panic!("an available {backend:?} executor opens: {error}"));
            let form = ConvertForm::reference(backend).unwrap().expect("a native backend lands");
            let records = std::env::temp_dir().join(format!("convert-line-{}-{backend:?}", std::process::id()));
            let store = seismic::measure::JsonFileStore::new(&records);
            let mut measurer = Measurer::new(crate::SEARCH_SETTINGS.error_rate, crate::MIN_SAMPLE_SECONDS);
            let deadline = super::super::requests::JobDeadlines::new(std::time::Instant::now(), std::time::Duration::from_secs(300));
            let requests = super::super::Outstanding { standing: vec![super::super::PointRequest::Convert(form)], loads: Vec::new() };
            let mut visited = Vec::new();
            let ended = super::super::requests::measure(&mut measurer, &seismic::Charges::tally(&device), &store, &requests, deadline, &mut |_| Attempt::Proceed, &mut |key, outcome| {
                visited.push(format!("{}: {outcome:?}", key.point["converted"]));
            })
            .unwrap();
            assert!(ended.ended.is_empty() && ended.failures.is_empty(), "{backend:?}: {ended:?}");
            let costs = ConvertCosts::stored(device.topology(), device.info(), form, &store)
                .unwrap_or_else(|error| panic!("{backend:?}: {error:?}: {visited:?}"));
            assert!(costs.line.terms().slope() > 0. && costs.record_seconds > 0., "{backend:?}: {:?}", costs.line);
            std::fs::remove_dir_all(records).unwrap();
        }
    }

    #[test]
    fn host_and_volume_keys_are_independent_of_gpu_executor() {
        let topology = seismic::Devices::discover(&[]).unwrap().topology();
        let dir = std::env::temp_dir();
        let storage_key = StorageCosts::key(&topology, &dir, "full").unwrap();
        assert!(matches!(storage_key.subject, seismic::PointSubject::Volume { .. }));
        let volume_key = VolumeCosts::key(&topology, &dir, None, seismic_io::Curve::SCHEMA, "rate", &[("read", 4096)]).unwrap();
        assert!(matches!(volume_key.subject, seismic::PointSubject::Volume { .. }));
        let mem_key = MemoryCosts::key(&topology, 8, 64 << 20, 64 << 20);
        assert!(matches!(mem_key.subject, seismic::PointSubject::Host(_)));
        let form = CpuForm::reference(seismic::BackendName::Cuda).unwrap().unwrap();
        let cpu_key = form.key(&topology, "one");
        assert!(matches!(cpu_key.subject, seismic::PointSubject::Host(_)));
        assert!(cpu_key.configuration.contains_key("threads"));
    }

    #[test]
    fn copying_drop_stops_and_joins_background_thread() {
        let store = seismic::measure::HeldStore::default();
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let finished = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (stopping, done) = (stop.clone(), finished.clone());
        let thread = std::thread::spawn(move || {
            while !stopping.load(std::sync::atomic::Ordering::Relaxed) {
                std::thread::yield_now();
            }
            done.store(true, std::sync::atomic::Ordering::Release);
            Ok(())
        });
        {
            let _copying = Copying { stop: stop.clone(), thread: std::sync::Mutex::new(Some(thread)), store: &store };
        }
        assert!(stop.load(std::sync::atomic::Ordering::Relaxed));
        assert!(finished.load(std::sync::atomic::Ordering::Acquire));
    }

    #[test]
    fn tier_copy_and_convert_measure_demand_cover_peak_probe_allocations() {
        const GRANULE: u64 = 2 * 1024 * 1024;
        let (records, bytes) = TIER_COPY_PROBE;
        let probe = records * bytes;
        let (h, f) = STALL_GEMV_PROBE;
        let gemv_weights = h * f * 2;
        let (zc_k, zc_h, zc_f) = ROUTED_ZC_PROBE;
        let zc_shared = (2 * zc_k * zc_h * zc_f).next_multiple_of(GRANULE);
        let tier = TierCopyCosts::measure_demand(GRANULE);
        assert_eq!(tier.device, probe + gemv_weights + GRANULE, "transfer dest + GEMV weights + 1 granularity block for small tensors");
        assert_eq!(tier.shared, probe.max(zc_shared), "host-shared probe buffer covers peak of tier-copy and routed zero-copy probes");

        let form = ConvertForm::reference(seismic::BackendName::Cuda)
            .expect("cuda reference convert form")
            .expect("cuda has a reference convert form");
        let convert = form.measure_demand(GRANULE).expect("convert demand computes");
        assert!(convert.device >= 2 * GRANULE, "convert demand covers staging and resident tensors");
        assert_eq!(convert.shared, GRANULE, "convert shared metadata rounds to 1 granularity block");
    }

    #[test]
    fn stall_key_uses_readonly_gemv_probe_distinct_from_tier_copy() {
        let reports = seismic::fixtures::rtx3090();
        let topology = seismic::fixtures::topology(&reports);
        let cuda = topology
            .executors()
            .iter()
            .find(|executor| executor.backend() == seismic::BackendName::Cuda)
            .expect("rtx3090 fixture has a CUDA executor");
        let identity = executor_identity(&topology, cuda).unwrap();
        let copy_key = match TierCopyCosts::key(&identity, cuda.backend(), cuda.forms_tensor_operations(), 1) {
            Ok(key) => key,
            Err(err) if err.to_string().contains("NVRTC is unavailable") => return,
            Err(err) => panic!("unexpected TierCopyCosts::key error: {err}"),
        };
        let alone_key = TierCopyCosts::stall_key(&identity, cuda.backend(), cuda.forms_tensor_operations(), Beside::Alone).unwrap();
        let beside_key = TierCopyCosts::stall_key(&identity, cuda.backend(), cuda.forms_tensor_operations(), Beside::Copy).unwrap();
        assert_ne!(alone_key.kernels, copy_key.kernels, "stall probe must use read-only GEMV, not VRAM-write routed_copy");
        assert_eq!(alone_key.kernels, beside_key.kernels);
        assert_eq!(alone_key.configuration.get("copy_stall"), Some(&2));
        assert_eq!(alone_key.configuration.get("rows"), Some(&STALL_GEMV_PROBE.0));
        assert_eq!(alone_key.configuration.get("cols"), Some(&STALL_GEMV_PROBE.1));
        assert_ne!(alone_key.point, beside_key.point);
    }

    /// Host memory reader counts, CPU site record keys, standing requests, and
    /// host stream readers must all derive from `topology.host().processors`
    /// rather than live `seismic::threads::quota()`, so narrowing process
    /// affinity (`seismic::place_process`) after discovery cannot invalidate
    /// or make unfulfillable stored standing measurements.
    #[test]
    fn host_measurement_keys_follow_topology_quota_not_live_affinity() {
        let live = seismic::threads::quota().get();
        let quota = live + 7;
        let mut reports = seismic::fixtures::rtx3090();
        reports.processors = seismic::Processors::flat(
            (0..quota).collect(),
            std::num::NonZeroUsize::new(quota).unwrap(),
        );
        let topology = seismic::fixtures::topology(&reports);
        let cuda = topology
            .executors()
            .iter()
            .find(|executor| executor.backend() == seismic::BackendName::Cuda)
            .expect("rtx3090 fixture has a CUDA executor");
        let expected = quota as u64;

        assert_eq!(MemoryCosts::readers(&topology), expected);

        let standing = super::super::requests::standing(&topology, cuda, &std::env::temp_dir()).unwrap();
        assert!(
            standing.contains(&super::super::PointRequest::HostMemory { readers: expected }),
            "standing requests must key HostMemory by topology quota {expected}: {standing:?}"
        );

        let store = seismic::measure::HeldStore::default();
        let span = MemoryCosts::span(&topology);
        RecordStore::store(
            &store,
            &MemoryCosts::key(&topology, expected, span, 0),
            &Record::Measured(Timing { median: 1e-4, interval: None, samples: 8 }),
        )
        .unwrap();
        RecordStore::store(
            &store,
            &MemoryCosts::key(&topology, expected, span, span),
            &Record::Measured(Timing { median: 5e-3, interval: None, samples: 8 }),
        )
        .unwrap();
        assert!(
            matches!(
                MemoryCosts::priced(&topology, cuda, MemoryCosts::readers(&topology), &store),
                super::super::Priced::Measured(_)
            ),
            "MemoryCosts::priced must find records stored under topology quota"
        );
        assert!(
            !super::super::PointRequest::HostMemory { readers: expected }.outstanding(&topology, cuda, &store, None),
            "HostMemory standing request must be satisfied by records stored under topology quota"
        );

        let form = CpuForm::reference(seismic::BackendName::Cuda).unwrap().unwrap();
        let cpu_key = form.key(&topology, "workers");
        assert_eq!(
            cpu_key.configuration.get("threads").copied(),
            Some(expected),
            "CpuForm::key must key threads by topology quota {expected}, not live {live}"
        );
        for (term, median) in [("workers", 4.0), ("one", 1e-4), ("handshake", 2e-5), ("row", 1e-5)] {
            RecordStore::store(
                &store,
                &form.key(&topology, term),
                &Record::Measured(Timing { median, interval: None, samples: 8 }),
            )
            .unwrap();
        }
        assert!(
            matches!(CpuCosts::priced(&topology, cuda, &form, &store), super::super::Priced::Measured(_)),
            "CpuCosts::priced must find records stored under topology quota"
        );

        #[cfg(feature = "machine-line")]
        assert_eq!(
            super::super::line::host_readers(&topology).unwrap(),
            [expected, 2 * expected],
            "machine-line host_readers must derive from topology processors"
        );
    }

    #[test]
    fn flat_host_memory_line_is_pending_for_remeasure_and_unobtainable_settles_unavailable() {
        let topology = seismic::Inventory::discover(&[], seismic::ProgramStore::user()).unwrap().topology();
        let executor = topology.executors().first().expect("host topology has an executor");
        let readers = MemoryCosts::readers(&topology);
        let span = MemoryCosts::span(&topology);
        let store = seismic::measure::HeldStore::default();
        let zero_key = MemoryCosts::key(&topology, readers, span, 0);
        let span_key = MemoryCosts::key(&topology, readers, span, span);
        // A non-rising line (e.g. from a transient stall) stays Pending so a measurement job can overwrite it.
        RecordStore::store(&store, &zero_key, &Record::Measured(Timing { median: 5e-3, interval: None, samples: 1 })).unwrap();
        RecordStore::store(&store, &span_key, &Record::Measured(Timing { median: 4e-3, interval: None, samples: 1 })).unwrap();
        assert!(matches!(MemoryCosts::priced(&topology, executor, readers, &store), super::super::Priced::Pending(_)));
        assert!(super::super::PointRequest::HostMemory { readers }.outstanding(&topology, executor, &store, None));
        // Remeasure hides Measured records so measure_all re-measures them, while preserving Unobtainable.
        let remeasure = Remeasure(&store);
        assert_eq!(RecordStore::load(&remeasure, &zero_key).unwrap(), None);
        RecordStore::store(&store, &span_key, &Record::Unobtainable { reason: Reason::new("flat twice") }).unwrap();
        assert!(matches!(RecordStore::load(&remeasure, &span_key).unwrap(), Some(Record::Unobtainable { .. })));
        assert!(matches!(MemoryCosts::priced(&topology, executor, readers, &store), super::super::Priced::Unavailable(_)));
        assert!(!super::super::PointRequest::HostMemory { readers }.outstanding(&topology, executor, &store, None));
    }

    #[test]
    fn sweeping_drop_stops_and_joins_background_threads() {
        let store = seismic::measure::HeldStore::default();
        let words = std::sync::Arc::new(vec![1u64; 4096]);
        let stop_flag = {
            let sweeping = Sweeping::start(words, 2, &store);
            sweeping.stop.clone()
        };
        assert!(stop_flag.load(std::sync::atomic::Ordering::Relaxed));
    }

    /// On a discrete GPU sharing `HostRam` with the CPU (`rtx3090`), a legacy
    /// cache missing the concurrent `DMA ∥ CPU` probe points reports `Pending`
    /// so only the new points are probed; once recorded, `TierCopyCosts::stored`
    /// derives `concurrent_host_byte_seconds = 1 / (B_dma + B_cpu)` and
    /// `joint_host_byte_seconds` clamps conservatively at `host_memory_byte_seconds`.
    /// On unified memory (`gb10`), `shares_host_ram_bus` is false so
    /// `concurrent_host_byte_seconds` is `None` without requiring those points.
    #[test]
    fn tier_copy_stored_probes_concurrent_host_bus_on_discrete_and_skips_on_unified() {
        let populate_base = |topology: &DeviceTopology, executor: &Executor, store: &seismic::measure::HeldStore| {
            let identity = executor_identity(topology, executor).unwrap();
            let (backend, tensor_ops) = (executor.backend(), executor.forms_tensor_operations());
            let (records, bytes) = TIER_COPY_PROBE;
            let grid = magnitude_kernels::LIST_BLOCKS;
            let put = |key: PointKey, median: f64| {
                RecordStore::store(store, &key, &Record::Measured(Timing { median, interval: None, samples: 4 })).unwrap();
            };
            put(TierCopyCosts::key(&identity, backend, tensor_ops, 1).unwrap(), 4e-3);
            put(TierCopyCosts::key(&identity, backend, tensor_ops, grid).unwrap(), 2e-3);
            put(TierCopyCosts::stall_key(&identity, backend, tensor_ops, Beside::Alone).unwrap(), 1e-3);
            put(TierCopyCosts::stall_key(&identity, backend, tensor_ops, Beside::Copy).unwrap(), 1.1e-3);
            for direction in [Direction::In, Direction::Out] {
                put(TierCopyCosts::transfer_key(&identity, 1, direction), 5e-6 + bytes as f64 / 20e9);
                put(TierCopyCosts::transfer_key(&identity, records, direction), 5e-6 + (records * bytes) as f64 / 20e9);
            }
            if let Some(element) = super::super::executor_costs::chain_element(backend) {
                let zc_bytes = TierCopyCosts::routed_zerocopy_bytes(element).unwrap() as f64;
                put(
                    TierCopyCosts::routed_zerocopy_key(&identity, backend, tensor_ops, element).unwrap(),
                    zc_bytes / 18e9,
                );
            }
            identity
        };

        // Pick a discrete/unified topology pair whose backend can form kernel
        // identities on this host (Metal on macOS; Vulkan/CUDA on Linux).
        let (discrete, unified, backend) = if cfg!(target_os = "macos") {
            (
                seismic::fixtures::recorded::m4_pro_without_unified_memory(),
                seismic::fixtures::recorded::m4_pro(),
                seismic::BackendName::Metal,
            )
        } else {
            (
                seismic::fixtures::recorded::rtx3090(),
                seismic::fixtures::recorded::gb10(),
                seismic::BackendName::Vulkan,
            )
        };

        // Discrete GPU: shares HostRam bus with CPU.
        let discrete_exec = discrete.executors().iter().find(|e| e.backend() == backend).unwrap();
        assert!(discrete.shares_host_ram_bus(discrete_exec));
        let store = seismic::measure::HeldStore::default();
        let identity = populate_base(&discrete, discrete_exec, &store);

        // Legacy cache without concurrent probe points -> Unrecorded / Pending (re-probes cleanly).
        assert!(matches!(
            TierCopyCosts::stored(&discrete, discrete_exec, &store),
            Err(TierCopyError::Unrecorded { point: TierCopyPoint::ConcurrentDma })
        ));
        assert!(matches!(
            TierCopyCosts::priced(&discrete, discrete_exec, &store),
            super::super::Priced::Pending(_)
        ));

        // Record concurrent DMA (20 GB/s) and CPU (24 GB/s) -> B_joint = 44 GB/s.
        let (records, bytes) = TIER_COPY_PROBE;
        let readers = MemoryCosts::readers(&discrete);
        let span = MemoryCosts::span(&discrete);
        RecordStore::store(
            &store,
            &TierCopyCosts::concurrent_dma_key(&identity, readers, span),
            &Record::Measured(Timing { median: (records * bytes) as f64 / 20e9, interval: None, samples: 4 }),
        )
        .unwrap();
        RecordStore::store(
            &store,
            &TierCopyCosts::concurrent_cpu_key(&identity, readers, span),
            &Record::Measured(Timing { median: span as f64 / 24e9, interval: None, samples: 4 }),
        )
        .unwrap();

        let costs = TierCopyCosts::stored(&discrete, discrete_exec, &store).expect("stored with concurrent points");
        let b_joint = 1. / costs.concurrent_host_byte_seconds.expect("discrete GPU has concurrent_host_byte_seconds");
        assert!((b_joint - 44e9).abs() / 44e9 < 1e-12, "expected 44 GB/s, got {b_joint}");
        // Clamped conservatively at host_memory_byte_seconds:
        assert!((costs.joint_host_byte_seconds(1. / 47.8e9) - 1. / 44e9).abs() < 1e-18);
        assert!((costs.joint_host_byte_seconds(1. / 40.0e9) - 1. / 40.0e9).abs() < 1e-18);

        // Unified memory: no shared HostRam bus -> succeeds without concurrent probe points.
        let unified_exec = unified.executors().iter().find(|e| e.backend() == backend).unwrap();
        assert!(!unified.shares_host_ram_bus(unified_exec));
        let unified_store = seismic::measure::HeldStore::default();
        populate_base(&unified, unified_exec, &unified_store);
        let unified_costs = TierCopyCosts::stored(&unified, unified_exec, &unified_store).expect("unified GPU needs no concurrent points");
        assert_eq!(unified_costs.concurrent_host_byte_seconds, None);
    }

    /// Regression for BUG-066: when stored `copy_stall` records fail with
    /// `TierCopyError::FasterBeside`, `PointRequest::TierCopy.outstanding(...)`
    /// MUST agree with `TierCopyCosts::priced(...)` (`Pending`) so in-process
    /// `measure_tier_copy` / `measure_in_process` run the `Remeasure` pass
    /// instead of skipping measurement and leaving `shared.copy == None`.
    /// Once remeasured to valid overlapping intervals (or `Unobtainable`),
    /// `outstanding(...)` clears.
    #[test]
    fn tier_copy_faster_beside_stays_outstanding_until_remeasured_or_unobtainable() {
        let (topology, backend) = if cfg!(target_os = "macos") {
            (seismic::fixtures::recorded::m4_pro(), seismic::BackendName::Metal)
        } else {
            (seismic::fixtures::recorded::gb10(), seismic::BackendName::Vulkan)
        };
        let executor = topology.executors().iter().find(|e| e.backend() == backend).unwrap();
        let identity = executor_identity(&topology, executor).unwrap();
        let tensor_ops = executor.forms_tensor_operations();
        let (records, bytes) = TIER_COPY_PROBE;
        let grid = magnitude_kernels::LIST_BLOCKS;
        let store = seismic::measure::HeldStore::default();
        let put = |key: PointKey, timing: Timing| {
            RecordStore::store(&store, &key, &Record::Measured(timing)).unwrap();
        };
        put(TierCopyCosts::key(&identity, backend, tensor_ops, 1).unwrap(), Timing { median: 4e-3, interval: None, samples: 4 });
        put(TierCopyCosts::key(&identity, backend, tensor_ops, grid).unwrap(), Timing { median: 2e-3, interval: None, samples: 4 });
        for direction in [Direction::In, Direction::Out] {
            put(
                TierCopyCosts::transfer_key(&identity, 1, direction),
                Timing { median: 5e-6 + bytes as f64 / 20e9, interval: None, samples: 4 },
            );
            put(
                TierCopyCosts::transfer_key(&identity, records, direction),
                Timing { median: 5e-6 + (records * bytes) as f64 / 20e9, interval: None, samples: 4 },
            );
        }
        if let Some(element) = super::super::executor_costs::chain_element(backend) {
            let zc_bytes = TierCopyCosts::routed_zerocopy_bytes(element).unwrap() as f64;
            put(
                TierCopyCosts::routed_zerocopy_key(&identity, backend, tensor_ops, element).unwrap(),
                Timing { median: zc_bytes / 18e9, interval: None, samples: 4 },
            );
        }

        // Simulate transient `FasterBeside`: `beside_high < alone_low`.
        let alone_key = TierCopyCosts::stall_key(&identity, backend, tensor_ops, Beside::Alone).unwrap();
        let copy_key = TierCopyCosts::stall_key(&identity, backend, tensor_ops, Beside::Copy).unwrap();
        put(alone_key.clone(), Timing { median: 1.0e-3, interval: Some((0.95e-3, 1.05e-3)), samples: 8 });
        put(copy_key.clone(), Timing { median: 0.75e-3, interval: Some((0.72e-3, 0.78e-3)), samples: 8 });

        assert!(matches!(
            TierCopyCosts::stored(&topology, executor, &store),
            Err(TierCopyError::FasterBeside { .. })
        ));
        assert!(matches!(
            TierCopyCosts::priced(&topology, executor, &store),
            super::super::Priced::Pending(_)
        ));
        assert!(
            super::super::PointRequest::TierCopy.outstanding(&topology, executor, &store, None),
            "FasterBeside must remain outstanding so measure_tier_copy / measure_in_process remeasure it"
        );

        // `Remeasure` hides `Measured` entries so the remeasure pass overwrites them.
        let remeasure = Remeasure(&store);
        assert_eq!(RecordStore::load(&remeasure, &alone_key).unwrap(), None);
        assert_eq!(RecordStore::load(&remeasure, &copy_key).unwrap(), None);

        // After remeasurement produces overlapping intervals, `stored` succeeds
        // and `outstanding` clears.
        put(alone_key, Timing { median: 0.754e-3, interval: Some((0.679e-3, 0.796e-3)), samples: 25 });
        put(copy_key.clone(), Timing { median: 0.729e-3, interval: Some((0.725e-3, 0.737e-3)), samples: 8 });
        let costs = TierCopyCosts::stored(&topology, executor, &store).expect("overlapping stall intervals resolve");
        assert_eq!(costs.stall_share, 0.0);
        assert!(!super::super::PointRequest::TierCopy.outstanding(&topology, executor, &store, None));

        // If remeasurement still fails and writes `Unobtainable`, `priced`
        // settles to `Unavailable` and `outstanding` clears cleanly.
        RecordStore::store(&store, &copy_key, &Record::Unobtainable { reason: Reason::new("faster beside twice") }).unwrap();
        assert!(matches!(
            TierCopyCosts::priced(&topology, executor, &store),
            super::super::Priced::Unavailable(_)
        ));
        assert!(!super::super::PointRequest::TierCopy.outstanding(&topology, executor, &store, None));
    }

    }
