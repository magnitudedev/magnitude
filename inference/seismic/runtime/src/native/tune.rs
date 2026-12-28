//! Native tuning serves no candidate its unit's numerical requirement has
//! not admitted against the unit's native default at every timed point. A
//! challenger takes its two tests, its matched rounds and its numerical
//! witnesses, in the order the unit's observations give ([`Sequence`]):
//! witnessed first, it is admitted in its first observed execution at each
//! timed point before it is sampled; timed first, it is sampled
//! unwitnessed and witnessed only when its rounds leave it ahead, a
//! challenger that could be served. The witnesses outside the timed points
//! are covered once, for a leader about to be served
//! ([`Stage::Promote`]). Host comparison remains outside the device
//! interval.
//! A search and a survey use the same evidence. Timing normalization and
//! reuse do not confer numerical eligibility.
//!
//! A unit serves a legal choice from its mandatory work on ([`UnitSearch`]):
//! its canonical defaults, replaced only by a challenger whose lead over it
//! was resolved in matched rounds ([`super::sampling`]) and that was
//! covered. Its optional work comes in
//! pieces, each priced before it starts from this load's observations of
//! its operations' classes ([`Quote`], [`Footprint`]). The consumer owns
//! admission and the original cutoff. Runtime checks that cutoff between
//! submissions and witnesses, retaining completed evidence when work is
//! interrupted. Expiry is neither a numerical nor an execution rejection.

pub use super::admission::{
    BF16_ROUNDING_RMS, Constraint, GOVERNING_STEP, GoverningStep, MARGIN_BITS,
    NumericalObservation, NumericalRequirement, Reselection, Violation, admit, governing_ratio,
    reselect,
};
use super::budget::{Footprint, Linear, Observed, PointPrices, Quote};
use seismic_lang::checked::OnDevice;
pub use super::comparison::{
    COMPARISON_VERSION, Difference, StepPower, SubjectComparison, SubjectMeasurement,
};
use super::plan::{self, PointShape};
use super::sampling::{Rates, Sequence};
use super::search::{Cost, LaunchKey, ParameterValues, SearchSettings};
use super::survey::{SurveyIndex, SurveyRecord, SurveyedPoint, SurveyedRow, SurveyedWork, WorkOutcome};
use super::timing::{OutputPool, PointTiming};
use super::validation::{PreparedPoint, Validator};
use super::{FormationClass, HeldPrograms, NativePrepared, Rendered};
use crate::api::device::DeviceInner;
use crate::memory::Charges;
use crate::api::kernel::{EncodedArgs, PrepareError};
use crate::api::{CallError, TensorError};
use seismic_compiler::errors::ExecutionError;
use seismic_compiler::prepared::{validate_invocation, InvocationContract};
use seismic_lang::checked::{
    CheckedModule, NativeImplementation, NativeParameter, NativeSpecialization,
};
use seismic_lang::entry::{ElementBindings, LogicalEntry, ParameterKind, Writer};
use seismic_lang::expr::SymbolValue;
use seismic_lang::ids::EntryId;
use seismic_lang::registry::BackendName;
use seismic_measure::{
    median, median_of, sample, warm, Clock, Counted, Deadline, Raise, Rounds, Shuffle, Slotted,
    Tally, Verdict, WorkError,
};
pub use seismic_native_target::process::{return_freed_pages, ProcessFootprint, ProcessId, ProcessMemory};
pub use seismic_native_target::workers::{Narrowed, Workers};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::ops::Range;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::cpu::CpuNativeKernels;

/// Restores a point's `&mut` tensors to their initial contents.
pub type TuningInitializer<'a> = Box<dyn FnMut() -> Result<(), TensorError> + 'a>;

/// One workload the tuned implementation serves, described before its
/// inputs exist: they are built only when the tuner first needs the point.
#[derive(Clone, Debug)]
pub struct PointSpec {
    pub label: String,
    /// Invocation demand for this workload; objective and allocation use
    /// demand times actual elapsed service, not independently normalized classes.
    pub weight: f64,
    /// Served-region identity for discovery and keyed reuse. Region labels
    /// do not renormalize the global expected elapsed-service objective.
    pub class: Option<String>,
    /// The point's cost relative to the unit's other points. Points come in
    /// ascending cost; the tuner predicts a point's time from the previous
    /// one's by the ratio of their costs.
    pub cost: f64,
    /// The census measures the defaults here: the point's time stands for
    /// its workload when the consumer divides its tuning time among units.
    /// This discovery membership is independent of the full numerical contract.
    /// A zero-demand bootstrap point may be selected to price later discovery.
    pub census: bool,
}

fn discovery_selected(points: &[PointState], index: usize) -> bool {
    if points.iter().any(|point| point.spec.census) {
        points[index].spec.census
    } else {
        points[index].spec.weight > 0.0
    }
}

/// Which numerical witnesses represent the performance workload. Distinct
/// adversarial witnesses do not imply additional served invocations; genuine
/// layer/weight rotations can explicitly retain every witness in the workload.
#[derive(Clone, Debug)]
pub enum WorkloadRotation {
    All,
    Selected(Vec<usize>),
}

impl WorkloadRotation {
    fn indices(&self, witnesses: usize) -> Result<Vec<usize>, TuneError> {
        let indices = match self {
            Self::All => (0..witnesses).collect(),
            Self::Selected(indices) => indices.clone(),
        };
        let unique = indices.iter().copied().collect::<BTreeSet<_>>();
        if indices.is_empty()
            || unique.len() != indices.len()
            || indices.iter().any(|index| *index >= witnesses)
        {
            return Err(TuneError::Declaration(
                "performance workload must select nonempty, distinct numerical witness indices"
                    .into(),
            ));
        }
        Ok(indices)
    }
}

/// A point's inputs.
pub struct PointInputs<'a> {
    /// Complete argument sets required by numerical validation.
    pub rotation: Vec<EncodedArgs>,
    /// The declared performance workload, independent of adversarial witnesses.
    pub workload: WorkloadRotation,
    /// Required when the entry has `&mut` parameters: called before every
    /// reference and validated invocation, it restores all writable tensors
    /// in every rotation. Timed passes after validation run without it.
    pub initialize: Option<TuningInitializer<'a>>,
    /// The leading-axis rows each named `&mut` parameter's entry writes. A
    /// `&mut` parameter absent here is observed whole, as written
    /// everywhere.
    pub written: BTreeMap<String, WrittenRows>,
}

/// The leading-axis rows of a `&mut` parameter an entry writes at a point.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WrittenRows {
    pub rows: Range<u64>,
    /// Observe the parameter's other rows too. The entry may not write
    /// them: a candidate must leave them the default's bit for bit. They
    /// are not read otherwise.
    pub observe_rest: bool,
}

/// The points of one tuning unit, whose inputs are built on request and
/// held by the tuner only while its work uses them.
pub trait PointSource<'a> {
    /// The tuner gave up the inputs it was built for `point`: drop what the
    /// source kept of them. A later [`PointSource::build`] builds them again.
    fn release(&mut self, _point: usize) {}
    /// Every point, in ascending cost.
    fn points(&self) -> Vec<PointSpec>;
    /// The dimensions of calls the unit's configuration serves at shapes its
    /// points' inputs do not take (a point's rows over more history segments
    /// than its inputs hold), each naming every dimension its launches read.
    /// A configuration is formed for all of them, so one whose launches at
    /// any exceed the formed functions' or the device's limits is excluded
    /// as it is formed, before it is measured or chosen; the defaults must
    /// launch at every one.
    fn served(&self) -> Vec<BTreeMap<String, u64>> {
        Vec::new()
    }
    /// Build point `point`'s inputs, or say why they cannot be built.
    fn build(&mut self, point: usize) -> Result<PointInputs<'a>, BuildError>;
    /// A survey ([`Strategy::Survey`]) came this far: reported once its
    /// configurations are counted, before it forms any, and as each batch
    /// of them is formed and measured.
    fn surveyed(&mut self, _progress: SurveyProgress) {}
}

/// How far a survey has come through the configurations it forms and
/// measures ([`PointSource::surveyed`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurveyProgress {
    /// Every configuration the survey forms and measures: the defaults,
    /// and one standing for each work at a point no other runs.
    pub configurations: usize,
    /// Those whose formation ran (some may have been excluded by it).
    pub formed: usize,
    /// Those whose measurement ran (or which their formation excluded).
    pub measured: usize,
}

/// Why a point's inputs were not built.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BuildError {
    /// The device refused an allocation the inputs need: `required` bytes
    /// where it could take `available`. Not the unit's failure: the point
    /// is priced at what its build demanded and offered again once that is
    /// free ([`build_point`]).
    Refused { required: u64, available: u64 },
    /// The inputs cannot be built; the unit fails.
    Failed(String),
}

impl fmt::Display for BuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Refused {
                required,
                available,
            } => write!(
                f,
                "the device refused {required} bytes of inputs with {available} available"
            ),
            Self::Failed(detail) => f.write_str(detail),
        }
    }
}

impl From<String> for BuildError {
    fn from(detail: String) -> Self {
        Self::Failed(detail)
    }
}

impl From<&str> for BuildError {
    fn from(detail: &str) -> Self {
        Self::Failed(detail.to_owned())
    }
}

impl BuildError {
    /// A build that failed with `error`: a refusal where the device refused
    /// an allocation, else a failure.
    fn of(error: impl Refusal + fmt::Display) -> Self {
        match error.refusal() {
            Some((required, available)) => Self::Refused {
                required,
                available,
            },
            None => Self::Failed(error.to_string()),
        }
    }
}

impl From<ExecutionError> for BuildError {
    fn from(error: ExecutionError) -> Self {
        Self::of(error)
    }
}

impl From<TensorError> for BuildError {
    fn from(error: TensorError) -> Self {
        Self::of(error)
    }
}

impl From<CallError> for BuildError {
    fn from(error: CallError) -> Self {
        Self::of(error)
    }
}

/// A point with its inputs built.
pub(crate) struct TuningPoint<'a> {
    pub label: String,
    /// Invocation demand for this workload; objective and allocation use
    /// demand times actual elapsed service, not independently normalized classes.
    pub weight: f64,
    /// Served-region identity for discovery and keyed reuse. Region labels
    /// do not renormalize the global expected elapsed-service objective.
    pub class: Option<String>,
    pub rotation: Vec<EncodedArgs>,
    pub(super) workload: Vec<usize>,
    /// Cold copies of the workload rotation, which timed passes run after
    /// it ([`super::point::cold_copies`]); none for a point that is only
    /// observed.
    pub(super) copies: Vec<EncodedArgs>,
    pub initialize: Option<TuningInitializer<'a>>,
    pub written: BTreeMap<String, WrittenRows>,
}

impl<'a> TuningPoint<'a> {
    fn new(spec: &PointSpec, inputs: PointInputs<'a>) -> Result<Self, TuneError> {
        if inputs.rotation.is_empty() {
            return Err(TuneError::NoPoints);
        }
        let workload = inputs.workload.indices(inputs.rotation.len())?;
        Ok(Self {
            label: spec.label.clone(),
            weight: spec.weight,
            class: spec.class.clone(),
            rotation: inputs.rotation,
            workload,
            copies: Vec::new(),
            initialize: inputs.initialize,
            written: inputs.written,
        })
    }

    /// The point with the cold copies its timed passes on `charges`'
    /// device run, allocated through them.
    fn timed(mut self, charges: &Charges) -> Result<Self, BuildError> {
        if let Some(cold) = super::point::cold_bytes(charges.device()) {
            let workload = self
                .workload
                .iter()
                .map(|index| self.rotation[*index].clone())
                .collect::<Vec<_>>();
            self.copies = super::point::cold_copies(charges, &workload, cold).map_err(BuildError::of)?;
        }
        Ok(self)
    }
}

/// A configuration as recorded: its static values and parameter values.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Configuration {
    pub statics: BTreeMap<String, u64>,
    pub params: BTreeMap<String, u64>,
    /// Launch-local choices, indexed by launch ordinal.
    #[serde(default)]
    pub launches: Vec<BTreeMap<String, u64>>,
}

impl Configuration {
    /// `specialization` as a record states it.
    pub fn of(specialization: &NativeSpecialization) -> Self {
        Self {
            statics: specialization.statics().clone(),
            params: specialization.params().clone(),
            launches: {
                let mut launches = Vec::new();
                for ((ordinal, name), value) in specialization.launch_params() {
                    launches.resize_with(ordinal + 1, BTreeMap::new);
                    launches[*ordinal].insert(name.clone(), *value);
                }
                launches
            },
        }
    }

    pub fn specialization(&self) -> NativeSpecialization {
        let mut specialization = NativeSpecialization::new();
        for (name, value) in &self.statics {
            specialization = specialization.with_static(name.clone(), *value);
        }
        for (name, value) in &self.params {
            specialization = specialization.with_param(name.clone(), *value);
        }
        for (ordinal, launch) in self.launches.iter().enumerate() {
            for (name, value) in launch {
                specialization = specialization.with_launch_param(ordinal, name.clone(), *value);
            }
        }
        specialization
    }
}

/// Why a configuration was not chosen.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Exclusion {
    /// Formation failed: an authoring defect (compile error) or toolchain
    /// failure.
    Formation(String),
    /// The device rejected a call, for example a launch beyond its limits.
    Execution(String),
    /// Results or writable state disagree with the selected reference.
    Validation { point: String, detail: String },
    /// Measuring the configuration at a point failed.
    Measurement { point: String, detail: String },
    /// The device refused an allocation the configuration's work needs:
    /// `required` bytes where it could take `available`. Not the
    /// configuration's failure: the work did not fit the room it was given.
    Refused { required: u64, available: u64 },
}

/// The capacity refusal an error carries, as the bytes required and
/// available: the one reading of a refusal both builds ([`BuildError`]) and
/// measurements ([`Exclusion`]) classify by.
pub(crate) trait Refusal {
    fn refusal(&self) -> Option<(u64, u64)>;
}

impl Refusal for ExecutionError {
    fn refusal(&self) -> Option<(u64, u64)> {
        self.capacity_refusal()
    }
}

impl Refusal for CallError {
    fn refusal(&self) -> Option<(u64, u64)> {
        match self {
            CallError::Execution(error) => error.refusal(),
            _ => None,
        }
    }
}

impl Refusal for TensorError {
    fn refusal(&self) -> Option<(u64, u64)> {
        match self {
            TensorError::Execution(error) => error.refusal(),
            _ => None,
        }
    }
}

impl Exclusion {
    /// The exclusion of `error`: a refusal where the device refused an
    /// allocation ([`BuildError::of`]), else what `failed` makes of its
    /// text.
    fn of(error: BuildError, failed: impl FnOnce(String) -> Self) -> Self {
        match error {
            BuildError::Refused {
                required,
                available,
            } => Self::Refused {
                required,
                available,
            },
            BuildError::Failed(detail) => failed(detail),
        }
    }

    /// The exclusion of a call that failed with `error`: a refusal where the
    /// device refused an allocation, else an execution failure.
    pub(crate) fn execution(error: impl Refusal + fmt::Display) -> Self {
        Self::from(BuildError::of(error))
    }

    /// The exclusion of measuring at `point` failing with `error`: a
    /// refusal where the device refused an allocation, else a measurement
    /// failure.
    pub(crate) fn measuring(point: String, error: impl Refusal + fmt::Display) -> Self {
        Self::of(BuildError::of(error), |detail| Self::Measurement {
            point,
            detail,
        })
    }
}

impl From<BuildError> for Exclusion {
    /// A build's refusal is the point's; a failed build is an execution
    /// failure.
    fn from(error: BuildError) -> Self {
        Self::of(error, Self::Execution)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PointMeasurement {
    pub point: String,
    /// What the measurement depends on; configurations with the same key at
    /// a point share it.
    pub key: LaunchKey,
    /// The time of one call there. For the defaults, the median of their
    /// samples. For a challenger of a search, its time in the unit's
    /// canonical units: the median over its rounds of its sample's ratio
    /// to the served choice's sample of the same round, times the served
    /// choice's recorded time, and so through every choice served back to
    /// the defaults. Every recorded time of one unit is thereby comparable
    /// with every other, whichever choice each was measured beside and
    /// whatever clock the device ran at then; each choice between a
    /// configuration and the defaults adds the spread of one median of
    /// ratios to that comparison. The deviation is in the same units.
    pub median_seconds: f64,
    pub deviation_seconds: f64,
    /// The device seconds per call of every sample taken, as the device
    /// read them in that session: not in canonical units.
    pub samples: Vec<f64>,
    pub repetitions: usize,
    pub rotation_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Outcome {
    Measured {
        /// Candidate measurements at every point measured.
        points: Vec<PointMeasurement>,
        /// A nominal leader's measurement in the last session that gave
        /// its comparison with the served choice more rounds, which is
        /// then also `points` (empty for every other configuration, a
        /// challenger whose first session resolved its lead among them).
        confirmed: Vec<PointMeasurement>,
    },
    Excluded(Exclusion),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConfigurationRecord {
    pub configuration: Configuration,
    /// The artifact formed for it, stated once; none when none was formed.
    pub artifact: Option<String>,
    /// Its measurements against the default: the observation at every
    /// point it was held to, admitted or not, as indices into
    /// [`TuningResult::observations`]. None for the default, which is the
    /// reference. Whether a requirement admits it is a function of these
    /// ([`TuningResult::admitted`]), recorded nowhere.
    pub observations: Vec<usize>,
    pub outcome: Outcome,
    /// How the search formed it before it was first measured; none for the
    /// defaults, which the mandatory work forms, and for a survey's
    /// configurations.
    #[serde(default)]
    pub formation: Option<FormationRecord>,
    /// What each of its launches' programs uses, in ordinal order
    /// ([`NativePrepared::launch_programs`]); empty when nothing was
    /// formed.
    pub launches: Vec<Option<seismic_native_target::LaunchProgram>>,
}

/// How a search formed a configuration before it first measured it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FormationRecord {
    /// What the formation calls made for its piece took: the compile of
    /// what it runs that no held program had. A call is shared by every
    /// program it forms, so these are the seconds of all `programs`, not
    /// this configuration's part of them. Nothing when everything it runs
    /// was held.
    pub seconds: f64,
    /// The programs those calls formed (launch variants, or whole
    /// programs), its own among them and those of the configurations
    /// measured with it and next.
    pub programs: usize,
    /// No compiler ran for it: every program it runs was held by the
    /// search, live on the device or kept by the artifact store.
    pub reused: bool,
}

/// A tuning parameter as the tuner saw it: its declared values, the first
/// being the default.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeclaredParameter {
    pub name: String,
    #[serde(default)]
    pub launch: Option<usize>,
    pub arithmetic: bool,
    pub form: bool,
    pub values: Vec<u64>,
}

/// How the recorded configurations were reached.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum TuningMethod {
    /// The defaults, measured at the points discovered so far.
    Census,
    /// Every work of every surveyed configuration at each point, `samples`
    /// per point, and that record ([`SurveyRecord`]). The configurations
    /// recorded are the defaults and the one chosen, each composed from the
    /// work it runs at each point.
    Survey { samples: usize, record: SurveyRecord },
    /// A search of each independent group of the planned domain
    /// ([`GroupSearch`]): the groups of launches that run together, or the
    /// one group that is a program formed whole. `candidates` are the
    /// configurations the search asked the declared domain for, which is
    /// never produced whole: every base, nearby change, form
    /// representative, leader's neighbour and generated combination.
    /// `complete` when all of them were measured and the order asks for
    /// none more: every form's leader has every neighbour and every form
    /// one parameter from it measured.
    Search {
        groups: usize,
        candidates: usize,
        complete: bool,
    },
}

/// Where tuning time went.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TuningTime {
    /// Building the points' inputs.
    pub building_seconds: f64,
    /// Case fingerprinting and reference preparation/execution.
    pub reference_seconds: f64,
    pub forming_seconds: f64,
    pub measuring_seconds: f64,
    pub validating_seconds: f64,
    /// Untimed full-scope validation execution, excluding separately recorded references.
    #[serde(default)]
    pub scope_validation_seconds: f64,
}

/// A tuning point as recorded.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PointRecord {
    pub label: String,
    pub weight: f64,
    #[serde(default)]
    pub class: Option<String>,
}

/// Terminal serving authority, distinct from numerical witness evidence.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum TuningDisposition {
    QualifiedCandidate,
    /// The formed declaration default remains usable when the first allowance
    /// cannot qualify a candidate. This never supplies fidelity or service evidence.
    CanonicalFallback {
        artifact: String,
    },
    /// The declaration's numerical validation reference oracle is served when a
    /// distinct hardware-optimal default failed numerical admission under the
    /// caller's policy (e.g., F16 activations or strict alpha).
    ReferenceFallback {
        artifact: String,
    },
}

/// The complete, serializable outcome of tuning one implementation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TuningResult {
    pub disposition: TuningDisposition,
    pub tuning_identity: String,
    pub entry: String,
    pub backend: String,
    /// Points in the order given, with their weights and classes.
    pub points: Vec<PointRecord>,
    /// What `overall` was chosen under.
    pub requirement: NumericalRequirement,
    /// Every observation made of the unit's candidates, each made once, in
    /// the order made. A candidate's record names its own.
    pub observations: Vec<NumericalObservation>,
    /// Every choice the unit's search served, in turn: its canonical
    /// default, then each promotion. A promotion was timed, confirmed
    /// faster than the choice before it and covered at every point; no
    /// other candidate has that evidence.
    pub served: Vec<Configuration>,
    /// Set when the record is served under a requirement other than the
    /// one it was searched under ([`reselect`]).
    pub reselection: Option<Reselection>,
    pub implementation_identity: String,
    /// The parameters tuned, in declaration order.
    pub parameters: Vec<DeclaredParameter>,
    /// Every configuration reached, in the order reached.
    pub configurations: Vec<ConfigurationRecord>,
    /// The chosen configuration, for the consumer to prepare.
    pub overall: Configuration,
    pub method: TuningMethod,
    pub time: TuningTime,
    /// The coverage checks of this unit's leaders at the untimed served
    /// points; `None` when no leader reached one.
    #[serde(default)]
    pub coverage: Option<CoverageCheck>,
    /// What the formed defaults' launches use, in ordinal order
    /// ([`NativePrepared::launch_programs`]), whether or not they were
    /// measured.
    pub default_launches: Vec<Option<seismic_native_target::LaunchProgram>>,
}

/// How the coverage checks of a unit's leaders stand.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoverageOutcome {
    /// The served choice passed its check.
    Passed,
    /// Every leader checked failed: the choice before them is served.
    Failed,
}

/// The coverage checks of a unit's leaders: how they stand, and how many
/// leaders failed one.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CoverageCheck {
    pub outcome: CoverageOutcome,
    pub failed: usize,
}

impl TuningResult {
    /// Whether the record's requirement admits `record`'s measurements at
    /// every point it was held to, or the first constraint it violates.
    pub fn admitted(&self, record: &ConfigurationRecord) -> Result<(), Violation> {
        record
            .observations
            .iter()
            .try_for_each(|observation| admit(&self.observations[*observation], &self.requirement))
    }

    /// Configurations that could not be formed or that the requirement
    /// does not admit. Exceeding the caller's requirement does not itself
    /// prove a kernel defect.
    pub fn rejections(&self) -> impl Iterator<Item = &ConfigurationRecord> {
        self.configurations.iter().filter(|record| {
            matches!(record.outcome, Outcome::Excluded(Exclusion::Formation(_)))
                || self.admitted(record).is_err()
        })
    }
}

#[derive(Debug)]
pub enum TuneError {
    /// The entry has no native implementation for the device's backend, or
    /// the static values are incomplete.
    Declaration(String),
    NoPoints,
    Reference(String),
    NoValidatedCandidate(Vec<Exclusion>),
    /// A survey's domain override names an undeclared parameter or moves its
    /// default.
    Domain(String),
    /// The all-defaults configuration could not be formed, run or measured;
    /// it is the search's start and the validation reference.
    DefaultUnusable(Exclusion),
    /// The entry writes `parameter` in place, and `point` binds the same
    /// tensor for every configuration without an initializer to restore it.
    SharedMutableState {
        point: String,
        parameter: String,
    },
    /// A point's initializer failed.
    Initialization {
        point: String,
        detail: String,
    },
    /// Building a point's inputs failed.
    Inputs {
        point: String,
        detail: String,
    },
    /// The chosen artifact could not be retained for serving without forming it again.
    Handoff(String),
}

impl std::fmt::Display for TuneError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Declaration(message)
            | Self::Domain(message)
            | Self::Reference(message)
            | Self::Handoff(message) => {
                write!(f, "{message}")
            }
            Self::NoValidatedCandidate(failures) => write!(
                f,
                "no candidate passed numerical validation and measurement: {failures:?}"
            ),
            Self::NoPoints => f.write_str("tuning needs at least one point"),
            Self::DefaultUnusable(exclusion) => {
                write!(
                    f,
                    "the all-defaults configuration is unusable: {exclusion:?}"
                )
            }
            Self::SharedMutableState { point, parameter } => write!(
                f,
                "point `{point}` binds `&mut {parameter}` across configurations without an initializer"
            ),
            Self::Initialization { point, detail } => {
                write!(f, "initializing point `{point}` failed: {detail}")
            }
            Self::Inputs { point, detail } => {
                write!(f, "building the inputs of point `{point}` failed: {detail}")
            }
        }
    }
}

impl std::error::Error for TuneError {}

/// A time-bounded search (production).
#[derive(Clone, Debug)]
pub struct SearchPlan {
    /// The unit's budget: work is started only while its whole price fits
    /// what remains of it ([`Quote::fits`]). Work begun runs to its end.
    pub allowance: Duration,
    pub settings: SearchSettings,
    /// Minimum device time of one sample; sets repetitions per sample.
    pub min_sample_seconds: f64,
    /// Consumer hints for the search: values of entry parameters. An
    /// admissible hint with another value of a form parameter is that
    /// form's representative, in place of the nearest configuration of the
    /// form; the other hints are measured with the representatives.
    /// Inadmissible hints are skipped.
    pub start: Vec<ParameterValues>,
}

/// The work of every admissible configuration that runs work of its own,
/// measured and validated once at each point (development;
/// [`SurveyDomain`], [`super::survey`]). What is surveyed is what the caller
/// names: the declared domain with `domains` in place of the value lists
/// they name.
#[derive(Clone, Debug)]
pub struct SurveyPlan {
    /// Samples per point of every configuration.
    pub samples: usize,
    pub min_sample_seconds: f64,
    /// Replacement value lists for some parameters, widening the declared
    /// space. Each keeps every declared value.
    pub domains: BTreeMap<String, Vec<u64>>,
}

#[derive(Clone, Debug)]
pub enum Strategy {
    Search(SearchPlan),
    Survey(SurveyPlan),
}

/// How a [`UnitSearch`] measures and searches.
#[derive(Clone, Debug, PartialEq)]
pub struct UnitPlan {
    pub settings: SearchSettings,
    /// Minimum device time of one sample; sets repetitions per sample.
    pub min_sample_seconds: f64,
    /// Consumer hints, as [`SearchPlan::start`].
    pub start: Vec<ParameterValues>,
}

/// A unit's next piece of work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// Build one point's inputs and measure the defaults there.
    Discovery,
    /// Form the first representative of each structurally different form
    /// and measure and admit it at the timed points: a measurement like
    /// any other, of what no refinement inside a form can stand for. A
    /// consumer starts it ahead of every refinement.
    Form,
    /// Form a challenger and measure and admit it at the timed points, in
    /// rounds matched with the served choice ([`super::sampling`]).
    Measure,
    /// Convert a resolved lead into the served choice: coverage of the
    /// untimed witnesses, promotion. Its matched rounds beside the served
    /// choice have resolved it; it samples nothing more.
    Promote,
    /// Give a lead that is only nominal more matched rounds beside the
    /// served choice: the fewest in which it can resolve. Resolved as a
    /// lead, it is converted at once; resolved as a trail, it is dropped;
    /// unresolved, it stays a nominal lead. It is no budget already spent
    /// with nothing to show; it competes by value with the challengers
    /// still to measure.
    Confirm,
}

/// A whole piece of work that yields value, priced in full before it
/// starts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Work {
    pub stage: Stage,
    pub quote: Quote,
    /// The part of `quote` that is the work's compile: it runs off the
    /// device, so a caller may run it ahead of the rest while the device
    /// does other work ([`UnitSearch::forming`]).
    pub forming: Quote,
    /// Recoverable service relative to the unit's default. A lead
    /// ([`Stage::Promote`]): what it measured. A challenger
    /// ([`Stage::Measure`]): its remaining measured cost, an upper bound
    /// on recoverable service, not an expected gain. Discovery has no
    /// measured service yet and is scheduled separately.
    pub opportunity: f64,
    /// The bytes the work adds, at its most, to what is held when it
    /// starts: the inputs it has built that are not resident, and what its
    /// own operations hold while they run.
    pub footprint: Footprint,
}

/// What the load holds, as work is priced and admitted in bytes: the
/// process's `footprint` and, where a driver holds the device's
/// allocations outside the process (CUDA, Vulkan), the device's charges
/// `charged` beside it. The footprint holds what no ledger counts: the
/// heap, live and freed and not yet returned, with everything a toolchain
/// or a framework keeps (rendered sources and compiles, prepared kernels,
/// observations and records). A CPU device's allocations are the process's
/// own memory and a Metal device's are wired into its footprint, so there
/// the footprint is everything. Where the system reports no footprint,
/// what is known is the device's charges and `retained`, the bytes of the
/// unit's reference observations.
///
/// The footprint is the process's, not one unit's: what another unit's
/// compile holds while this unit's piece runs is counted with the piece.
/// Every byte is counted with exactly one piece that way (the pieces run
/// one after another on the device's thread), so the classes' prices sum to
/// what the load's work adds, whichever piece each byte is read with.
fn held_bytes(device: &DeviceInner, charged: u64, retained: u64, footprint: Option<u64>) -> u64 {
    match footprint {
        Some(footprint) if apart(device) => charged + footprint,
        Some(footprint) => footprint,
        None => charged + retained,
    }
}

/// Build point `index`'s inputs on `device`. A build the device refused
/// ([`BuildError::Refused`]) is not the unit's failure: its piece was
/// admitted on a footprint below what the build demands, which an unbuilt
/// point's price only forecasts. The point's price (`resident`) is raised to
/// what the build demanded: what it took of what the device's storage could
/// take before it ([`DeviceInner::room`]) until the refusal
/// left `available`, and the `required` bytes refused. `None` ends the
/// piece. Offered again at that price, it is admitted as any priced piece:
/// once enough is free, so the same allocation is not refused again, or
/// never, its unit then stopped for want of room. The point is built for
/// timing: with the cold copies of its workload ([`TuningPoint::timed`]),
/// which are part of its build.
fn build_point<'a>(
    charges: &Charges,
    source: &mut dyn PointSource<'a>,
    spec: &PointSpec,
    index: usize,
    resident: &mut Observed,
) -> Result<Option<TuningPoint<'a>>, TuneError> {
    let device = charges.device();
    let before = device.room(seismic_topology::Contract::DeviceOnly);
    // What the source built for a point that is not made is given up with
    // it: nothing holds the point, so nothing would give it up later.
    let built = match source.build(index) {
        Ok(inputs) => {
            let point = TuningPoint::new(spec, inputs);
            if point.is_err() {
                source.release(index);
            }
            point?
                .timed(charges)
                .inspect_err(|_| source.release(index))
        }
        Err(error) => {
            source.release(index);
            Err(error)
        }
    };
    match built {
        Ok(point) => Ok(Some(point)),
        Err(BuildError::Refused {
            required,
            available,
        }) => {
            let taken = before.saturating_sub(available);
            resident.observe(taken.saturating_add(required) as f64);
            Ok(None)
        }
        Err(BuildError::Failed(detail)) => Err(TuneError::Inputs {
            point: spec.label.clone(),
            detail,
        }),
    }
}

/// What a class of operation is taken to add to the bytes held when a
/// piece is admitted: the most one of its operations has added. A piece is
/// started only if its bytes fit what is free, and half of a class's
/// operations add more than its mean: admitted on the mean, they would
/// pass what admitted them. None before the class was observed.
fn most_bytes(class: &Observed) -> Option<f64> {
    class.price().map(|_| class.longest())
}

/// Whether a driver holds `device`'s allocations outside the process's
/// footprint.
fn apart(device: &DeviceInner) -> bool {
    match &device.kind {
        super::OpenedKind::Cuda(_) => true,
        #[cfg(not(target_os = "macos"))]
        super::OpenedKind::Vulkan(_) => true,
        _ => false,
    }
}

/// The most the process's footprint is known to have been over a piece of
/// work on `device`: the most of its `readings`, and, where the device's
/// allocations are in the footprint, no less than the footprint when the
/// piece `began` with what the ledgers rose by within the piece (`rise`:
/// the device's charges and the reference observations, each at its
/// high-water mark over what it was when the piece began). Every byte the
/// ledgers count is footprint there, so a piece that placed and released
/// device memory between two readings held at least that.
fn footprint_peak(
    device: &DeviceInner,
    began: Option<u64>,
    readings: Option<u64>,
    rise: u64,
) -> Option<u64> {
    if apart(device) {
        return readings;
    }
    readings
        .zip(began)
        .map(|(readings, began)| readings.max(began.saturating_add(rise)))
}

/// What was held over one piece of work ([`held_bytes`]) when the piece
/// began, at its most while it ran, and when it ended.
///
/// The most is exact for what Seismic's ledgers count, the device's
/// charges and the reference observations: their high-water marks are
/// started again with each piece. Where the device is apart the device's
/// mark stands beside the footprint; where its allocations are in the
/// footprint, the most is no less than the footprint when the piece began
/// with what the ledgers rose by within it ([`footprint_peak`]).
///
/// The footprint itself is read when the piece began, when its inputs were
/// resident and when it ended. What is not seen is what no ledger counts
/// and the process held and gave back between those readings: host heap of
/// the piece's own operations and of compiles running beside it, and what
/// a framework holds for a submission. The system keeps no high-water mark
/// of the footprint that can be started again; its mark for the life of
/// the process says so only for a piece that sets it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct PieceMemory {
    pub began_bytes: u64,
    pub peak_bytes: u64,
    pub ended_bytes: u64,
    /// The most Seismic's own ledgers counted over the piece: the device's
    /// high-water mark and the reference observations'. What a consumer
    /// holds to a ceiling on the device's charges; the fields above are
    /// everything held, which on a device whose allocations are in the
    /// process is the process's footprint, from before the load's tuning
    /// began.
    pub ledger_peak_bytes: u64,
    /// The process's footprint once the piece's inputs were built or
    /// restored: what its operations added to the host beyond the inputs
    /// it keeps resident is its footprint's peak over this, as
    /// [`NativeSearch::largest_footprint`] prices them on the device. None
    /// where the system reports no footprint.
    pub resident_footprint: Option<u64>,
}

impl PieceMemory {
    /// What the piece added at its most to what was held when it began.
    pub fn added(&self) -> u64 {
        self.peak_bytes.saturating_sub(self.began_bytes)
    }
}

/// Wall seconds by operation class: compiles, building points' inputs,
/// placing kernels and restoring state, observed invocations with their
/// readback and comparison, warming the device, timed submissions, and
/// whole checks of untimed points.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct Spent {
    pub compiling: f64,
    pub building: f64,
    pub placing: f64,
    pub witnessing: f64,
    pub warming: f64,
    pub sampling: f64,
    pub checking: f64,
    /// Planning the next piece: the search's requests of its declared
    /// domain.
    pub planning: f64,
    /// Forming the piece's programs where it runs, past the compiles it
    /// ran (`compiling`): assembling its configurations from them.
    pub forming: f64,
    /// Ranking what the piece measured and planning the piece after it.
    pub replanning: f64,
    /// Releasing the kernels the piece formed and no longer needs.
    pub releasing: f64,
}

impl Spent {
    fn since(self, earlier: Spent) -> Spent {
        Spent {
            compiling: self.compiling - earlier.compiling,
            building: self.building - earlier.building,
            placing: self.placing - earlier.placing,
            witnessing: self.witnessing - earlier.witnessing,
            warming: self.warming - earlier.warming,
            sampling: self.sampling - earlier.sampling,
            checking: self.checking - earlier.checking,
            planning: self.planning - earlier.planning,
            forming: self.forming - earlier.forming,
            replanning: self.replanning - earlier.replanning,
            releasing: self.releasing - earlier.releasing,
        }
    }
}

/// A piece of work completed or interrupted at the consumer's cutoff.
#[derive(Clone, Debug, PartialEq)]
pub struct Performed {
    pub stage: Stage,
    pub quote: Quote,
    pub actual: Duration,
    /// Optional work stopped at the consumer's cutoff; completed evidence
    /// remains, and no incomplete witness becomes a rejection.
    pub interrupted: bool,
    /// Where `actual` went, by operation class; the rest is host work
    /// between operations.
    pub spent: Spent,
    /// What each raise of the device's clock did within the piece, and
    /// each establishment of its gauge, in order ([`Clock`]).
    pub raises: Vec<Raise>,
    /// The served choice changed. The unit's record changed either way: a
    /// measurement, a verdict or the choice.
    pub promoted: bool,
    /// The footprint the piece was quoted, and what was held over it.
    pub footprint: Footprint,
    pub memory: PieceMemory,
}

/// Where a unit's search stands.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Standing {
    /// The cost of the served choice relative to the defaults: 1 until a
    /// challenger is promoted.
    pub cost: f64,
    /// Configurations measured so far.
    pub measured: usize,
    /// Configurations the search has asked its domain for, the defaults
    /// among them: all of the domain that exists, whichever way the
    /// implementation's programs are formed.
    pub generated: usize,
    /// Requests the search's sweeps have made of its declared domain: one
    /// for each assignment a sweep asked for, admitted or not. A sweep
    /// asks for an assignment once, so this follows `generated`, not the
    /// pieces planned times what was measured before each.
    pub requests: usize,
    /// Configurations the declaration's value lists name: the product of
    /// its parameters' value counts, which `where` can only reduce. None
    /// before the search is planned. The admissible ones are not counted
    /// before the search has asked for them all: once `exhausted`,
    /// `generated` is their number.
    pub declared: Option<u128>,
    /// The search has asked for everything its order reaches and measured
    /// it ([`GroupSearch::exhausted`]): the one way a search ends before
    /// its load's budget does.
    pub exhausted: bool,
    /// Programs the unit formed so far, each once, with `forming_seconds`
    /// what forming them took: launch variants where launches are formed
    /// separately, configurations where the program is formed whole. The
    /// defaults' programs, formed as preparation, are among them.
    pub programs: usize,
    /// What forming programs has taken so far.
    pub forming_seconds: f64,
}

pub struct TuneRequest<'r, 'a> {
    /// What the tuning allocates through: its device's charges.
    pub charges: &'r Charges,
    pub module: Arc<CheckedModule>,
    pub entry: EntryId,
    pub bindings: ElementBindings,
    /// Values of every static dimension.
    pub statics: NativeSpecialization,
    pub cpu: Option<&'static CpuNativeKernels>,
    pub points: &'r mut dyn PointSource<'a>,
    /// What every candidate is held to against the native default.
    pub validation: NumericalRequirement,
    pub strategy: Strategy,
}

/// Forms configurations of one entry's implementation.
struct Formation<'s> {
    charges: &'s Charges,
    module: &'s Arc<CheckedModule>,
    entry: EntryId,
    logical: &'s Arc<LogicalEntry>,
    bindings: &'s ElementBindings,
    cpu: Option<&'static CpuNativeKernels>,
    implementation: &'s OnDevice,
    /// The unit's defaults: what a launch's source is rendered at.
    default: &'s NativeSpecialization,
    /// The served shapes beyond the points' ([`PointSource::served`]).
    served: &'s [BTreeMap<String, u64>],
    /// What formations of this unit took: the one price of every formation
    /// of it, wherever it is quoted.
    price: &'s Mutex<FormationPrice>,
}

/// What one formation call of a unit's challengers forms: the launch
/// sources its challengers need, where launches are formed separately, or
/// one challenger's program, where the program is formed whole.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Formable {
    Launches(Vec<plan::LaunchSource>),
    Program(NativeSpecialization),
}

impl Formable {
    /// How many programs the call forms for its unit to hold: launch
    /// variants, or the one whole program.
    fn programs(&self) -> usize {
        match self {
            Self::Launches(sources) => sources.iter().map(|source| source.variants.len()).sum(),
            Self::Program(_) => 1,
        }
    }
}

/// What a formation call formed.
enum Product {
    Launches(Result<HeldPrograms, String>),
    Program(Result<Arc<NativePrepared>, Exclusion>),
}

/// How many formation calls run at once: each on a thread of its own, as
/// many as the host runs in parallel.
fn formation_threads(calls: usize) -> usize {
    seismic_threads::share().get().min(calls).max(1)
}

/// `form` each of `work` on the threads lent to `device`'s former, at most
/// [`formation_threads`] at once, and in turn on this thread without them;
/// what each formed, in order. No thread is started here: whoever owns the
/// load's formation owns its threads ([`Workers`]).
fn concurrently<W: Sync, R: Send>(
    device: &DeviceInner,
    work: &[W],
    form: impl Fn(&W) -> R + Sync,
) -> Vec<R> {
    match device.programs.workers() {
        Some(workers) => workers.each(work, form),
        None => work.iter().map(form).collect(),
    }
}

/// What a formation call does, known before it runs: its class, and for a
/// call that compiles the most entries one of its sources' compiles forms
/// (the sources compile at once).
type Formative = (FormationClass, usize);

/// What formations of a unit's challengers took, by what a formation does
/// ([`FormationClass`]): one that finds everything live on the device or
/// kept by the artifact store runs no compiler and takes about nothing,
/// and one that compiles took 0.9 to 3.5 s on an M4 Max. Which it is is
/// read from the device and the store before the formation starts, so
/// each is priced by its own class. One mean over both priced a compile
/// that took 2.21 s at 0.71 s.
///
/// A kept formation is priced by the mean of the unit's kept formations. A
/// call that compiles is priced by what it forms ([`Linear`]): the cost of
/// the call and the cost of each entry, from the most specific observations
/// this load has, in this order.
///
/// 1. The unit's own compile calls, once they were of two sizes: its
///    source's call cost and entry cost.
/// 2. The unit's own compile calls of one size, with the toolchain's
///    compiles of this load ([`Linear`] of the device's former) saying how
///    a call's time follows its size: the unit's mean call, scaled as the
///    toolchain's price moves from that size to the one asked. A unit's
///    source is its own (one took 3.1 to 4.3 s where another took 2.4 to
///    2.8 s under the same compiler), so its level is its own; how much of
///    a call is its entries is the compiler's.
/// 3. No compile of the unit: the toolchain's compiles of this load. Every
///    unit's compiles are calls of the same compiler, so one unit's are
///    evidence of what another's takes; a unit that starts late is priced
///    by them and not by the longest operation of any kind the load has
///    seen ([`Quote::fits`]).
///
/// Only a load whose toolchain has compiled nothing leaves a compile
/// unpriced. A piece of a program formed whole makes one call for each of
/// its challengers, [`formation_threads`] at once, and is priced by the
/// calls one thread makes in turn ([`Formation::quote`]). The canonical
/// program's formation is of neither class: it prices nothing; it is only
/// an operation the load completed.
#[derive(Default)]
struct FormationPrice {
    canonical: Duration,
    kept: Observed,
    compiled: Linear,
    /// What each program a compile of the unit formed added to the bytes
    /// held ([`held_bytes`]), read on the compile's own thread as it began
    /// and ended: the class the unit's held programs are priced by. The
    /// reading is the process's, so what the device's thread took or gave
    /// back meanwhile is in it, either way; the class's mean is over every
    /// compile of the unit, and a mean below nothing prices nothing.
    program_bytes: Observed,
    /// The formation calls made since a piece last took them, each with
    /// what it formed: what the configurations the next piece measures
    /// record of their formation ([`Programs::records`]).
    calls: Vec<(Formable, FormationRecord)>,
    /// The programs each formation asked about since the unit last formed
    /// anything forms, rendered: its class is read from them whenever it
    /// is asked ([`Rendered`]).
    rendered: BTreeMap<Formable, Rendered>,
}

impl FormationPrice {
    /// The price of one challenger formation call that does `formative`;
    /// none while nothing it can be priced by was observed. `toolchain`:
    /// what the device's toolchain's compiles took in this process.
    fn of(&self, (class, entries): Formative, toolchain: &Linear) -> Option<f64> {
        match class {
            FormationClass::Kept => self.kept.price(),
            FormationClass::Compiled => match (self.compiled.each(), self.compiled.mean()) {
                (Some(_), _) => self.compiled.price(entries),
                (None, Some((seconds, size))) => {
                    let scale = toolchain
                        .price(entries)
                        .zip(toolchain.price(size.round() as usize))
                        .filter(|(_, observed)| *observed > 0.)
                        .map_or(1., |(asked, observed)| asked / observed);
                    Some(seconds * scale)
                }
                (None, None) => toolchain.price(entries),
            },
        }
    }

    /// A challenger formation that did `formative`, as classed before it
    /// ran, took `seconds`. What it formed is not asked about again.
    fn observe(&mut self, (class, entries): Formative, seconds: Duration) {
        match class {
            FormationClass::Kept => self.kept.observe(seconds.as_secs_f64()),
            FormationClass::Compiled => self.compiled.observe(entries, seconds.as_secs_f64()),
        }
        self.rendered.clear();
    }

    /// The longest formation observed.
    fn longest(&self) -> Duration {
        self.canonical.max(Duration::from_secs_f64(
            self.kept.longest().max(self.compiled.longest()),
        ))
    }

    /// Everything formation has taken.
    fn total(&self) -> f64 {
        self.canonical.as_secs_f64() + self.kept.total() + self.compiled.total()
    }
}

/// The compile of a unit's next piece of work ([`UnitSearch::forming`]):
/// the launch sources its challengers run that no held program has, or the
/// whole programs of its challengers. It reads nothing of the unit's
/// search and submits nothing to the device, so it runs on any thread
/// while the device measures other work.
pub struct Forming {
    charges: Charges,
    module: Arc<CheckedModule>,
    entry: EntryId,
    logical: Arc<LogicalEntry>,
    bindings: ElementBindings,
    default: NativeSpecialization,
    cpu: Option<&'static CpuNativeKernels>,
    implementation: NativeImplementation,
    served: Vec<BTreeMap<String, u64>>,
    /// Each formation call, with the programs it forms rendered: what it
    /// does is read from them as it starts ([`Forming::run`]).
    work: Vec<(Formable, Rendered)>,
}

impl Forming {
    /// The threads the compile's calls run on at once: what its consumer
    /// counts against the threads the host has, so that every compile in
    /// flight runs on threads of its own, as it was priced
    /// ([`Formation::quote`]).
    pub fn threads(&self) -> usize {
        formation_threads(self.work.len())
    }

    /// Make every formation call, to the end. What each call does is read
    /// as it starts, not as it was priced: what other units formed and the
    /// store kept since may have made a compile priced as one a load, and
    /// observed in the class it was priced in, a load of 0.04 s priced the
    /// unit's next compile of 0.5 s at that (a GB10 load, 2026-10-12).
    pub fn run(self) -> Formed {
        let began = Instant::now();
        let held = |device: &DeviceInner| {
            held_bytes(
                device,
                device.allocated(),
                0,
                ProcessMemory::footprint_now(),
            )
        };
        let before = held(self.charges.device());
        let products = concurrently(self.charges.device(), &self.work, |(formable, rendered)| {
            let class = rendered.class(self.charges.device());
            let began = Instant::now();
            let product = match formable {
                Formable::Launches(sources) => Product::Launches(
                    NativePrepared::hold_launch_variants(
                        self.charges.device(),
                        &self.module,
                        self.entry,
                        &self.bindings,
                        &self.default,
                        &self.implementation,
                        sources,
                    )
                    .map_err(prepare_message),
                ),
                Formable::Program(specialization) => Product::Program(
                    NativePrepared::prepare_implementation(
                        self.charges.device(),
                        &self.module,
                        self.entry,
                        &self.logical,
                        self.bindings.clone(),
                        specialization.clone(),
                        self.cpu,
                        self.implementation.clone(),
                    )
                    .map_err(|error| Exclusion::Formation(prepare_message(error)))
                    .and_then(|kernel| serving(kernel, &self.served)),
                ),
            };
            (class, product, began.elapsed())
        });
        Formed {
            added_bytes: held(self.charges.device()) as f64 - before as f64,
            calls: self
                .work
                .into_iter()
                .zip(products)
                .map(|((formable, _), (class, product, elapsed))| FormedCall {
                    formable,
                    class,
                    product,
                    elapsed,
                })
                .collect(),
            elapsed: began.elapsed(),
        }
    }
}

/// A compile that ran ([`Forming::run`]), for its unit to hold
/// ([`UnitSearch::formed`]).
pub struct Formed {
    calls: Vec<FormedCall>,
    /// What the calls took together.
    elapsed: Duration,
    /// What was held when the calls ended beyond what was when they began.
    added_bytes: f64,
}

/// One formation call that ran: what it was to form, its class as it
/// started, what it formed and what it took.
struct FormedCall {
    formable: Formable,
    class: Formative,
    product: Product,
    elapsed: Duration,
}

impl UnitSearch<'_> {
    /// What building the inputs the unit holds took, each point's at its
    /// class's price: what giving them up is held to before the load has
    /// observed inputs given up. It frees what building them allocated and
    /// writes nothing.
    pub fn inputs_built(&self) -> Quote {
        let resident: Box<dyn Iterator<Item = usize> + '_> = match &self.progress {
            Progress::Ungrounded { .. } => return Quote::default(),
            Progress::Grounded {
                phase: SearchPhase::Discovering { slots, .. },
                ..
            } => Box::new(
                slots
                    .iter()
                    .enumerate()
                    .filter(|(_, timed)| timed.as_ref().is_some_and(|timed| timed.point.resident()))
                    .map(|(index, _)| index),
            ),
            Progress::Grounded {
                phase: SearchPhase::Searching(searching),
                ..
            } => Box::new(
                searching
                    .timed
                    .iter()
                    .copied()
                    .zip(searching.points.iter())
                    .filter(|(_, point)| point.resident())
                    .map(|(index, _)| index),
            ),
        };
        let mut built = Quote::default();
        for index in resident {
            built.add(self.points[index].build.price(), 1);
        }
        built
    }

}

/// Identity of the canonical program formed by a [`Grounding`]: units that
/// differ only in their served row range share one canonical program.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct GroundingKey {
    entry: EntryId,
    bindings: ElementBindings,
    default: NativeSpecialization,
    reference: Option<NativeSpecialization>,
}

/// The compile of a unit's canonical program ([`UnitSearch::grounding`]).
pub struct Grounding {
    charges: Charges,
    module: Arc<CheckedModule>,
    entry: EntryId,
    logical: Arc<LogicalEntry>,
    bindings: ElementBindings,
    default: NativeSpecialization,
    reference: Option<NativeSpecialization>,
    cpu: Option<&'static CpuNativeKernels>,
    implementation: NativeImplementation,
    served: Vec<BTreeMap<String, u64>>,
}

impl Grounding {
    /// The canonical program identity this grounding forms.
    pub fn canonical_key(&self) -> GroundingKey {
        GroundingKey {
            entry: self.entry,
            bindings: self.bindings.clone(),
            default: self.default.clone(),
            reference: self.reference.clone(),
        }
    }

    /// Form the canonical default program, and any distinct numerical
    /// validation reference concurrently so `Stage::Discovery` never blocks
    /// on synchronous single-threaded compilation. Reference formation
    /// failures are deferred to discovery so mandatory canonical preparation
    /// stays total.
    pub fn run(self) -> Grounded {
        let began = Instant::now();
        let kernel = NativePrepared::prepare_implementation(
            self.charges.device(),
            &self.module,
            self.entry,
            &self.logical,
            self.bindings.clone(),
            self.default,
            self.cpu,
            self.implementation.clone(),
        )
        .map_err(|error| TuneError::DefaultUnusable(Exclusion::Formation(prepare_message(error))))
        // Serving runs the defaults wherever no other choice stands.
        .and_then(|kernel| serving(kernel, &self.served).map_err(TuneError::DefaultUnusable));
        let elapsed = began.elapsed();
        let reference = if kernel.is_ok() {
            self.reference.and_then(|reference| {
                let ref_began = Instant::now();
                let formed = NativePrepared::prepare_implementation(
                    self.charges.device(),
                    &self.module,
                    self.entry,
                    &self.logical,
                    self.bindings,
                    reference,
                    self.cpu,
                    self.implementation,
                )
                .ok()
                .and_then(|ref_kernel| serving(ref_kernel, &self.served).ok());
                formed.map(|ref_kernel| (ref_kernel, ref_began.elapsed()))
            })
        } else {
            None
        };
        Grounded {
            kernel,
            reference,
            elapsed,
        }
    }
}

/// A canonical program that was formed ([`Grounding::run`]), for its unit
/// to take ([`UnitSearch::grounded`]).
pub struct Grounded {
    kernel: Result<Arc<NativePrepared>, TuneError>,
    reference: Option<(Arc<NativePrepared>, Duration)>,
    elapsed: Duration,
}

impl Grounded {
    /// What forming the program took.
    pub fn elapsed(&self) -> Duration {
        self.elapsed
    }
}

/// `kernel`, unless a launch of a call it serves at one of `served` exceeds
/// its formed functions' or the device's limits.
fn serving(
    kernel: Arc<NativePrepared>,
    served: &[BTreeMap<String, u64>],
) -> Result<Arc<NativePrepared>, Exclusion> {
    for dimensions in served {
        kernel.admits(dimensions).map_err(|error| {
            Exclusion::Execution(format!("at the served shape {dimensions:?}: {error}"))
        })?;
    }
    Ok(kernel)
}

impl Formation<'_> {
    /// What the one call forming `formable` does, read from the device's
    /// live programs and the artifact store before it starts.
    fn class(&self, formable: &Formable) -> Formative {
        self.rendered(formable).class(self.charges.device())
    }

    /// Whether forming `formable` renders any program for a toolchain.
    fn compiles(&self, formable: &Formable) -> bool {
        !matches!(self.rendered(formable), Rendered::Sources(sources) if sources.is_empty())
    }

    /// The programs the one call forming `formable` forms, rendered once
    /// for the unit ([`Rendered`]).
    fn rendered(&self, formable: &Formable) -> Rendered {
        let mut price = self.price.lock().expect("formation price lock");
        price
            .rendered
            .entry(formable.clone())
            .or_insert_with(|| match formable {
                Formable::Launches(sources) => NativePrepared::launch_variants_rendered(
                    self.charges.device(),
                    self.module.as_ref(),
                    self.entry,
                    self.bindings,
                    &self.default,
                    self.implementation,
                    sources,
                ),
                Formable::Program(specialization) => NativePrepared::implementation_rendered(
                    self.charges.device(),
                    self.module.as_ref(),
                    self.entry,
                    self.logical,
                    self.bindings,
                    specialization,
                    self.implementation,
                ),
            })
            .clone()
    }

    /// The quote of the calls forming `formables`: the calls of a class run
    /// [`formation_threads`] at once, so the class takes the price of its
    /// calls for those one thread makes in turn; of nothing when nothing
    /// is formed. Calls of a class nothing prices are one unknown, not one
    /// for each call: they are one kind of work. The one price of
    /// challenger formation, wherever it is quoted.
    fn quote(&self, formables: &[Formable]) -> Quote {
        self.quote_with(formables, true)
    }

    /// The compile portion of forming `formables` (`Work::forming`): omits
    /// unpriced `FormationClass::Kept` lookups (live-on-device or artifact
    /// cache hits that invoke no compiler) from `forming.unpriced` so the
    /// allocator bounds them by non-compile `longest`, never by `compiled`.
    fn compile_quote(&self, formables: &[Formable]) -> Quote {
        self.quote_with(formables, false)
    }

    fn quote_with(&self, formables: &[Formable], include_unpriced_kept: bool) -> Quote {
        let mut quote = Quote::default();
        let threads = formation_threads(formables.len());
        let toolchain = self.charges.device().programs.compiled();
        let formatives = formables
            .iter()
            .map(|formable| self.class(formable))
            .collect::<Vec<_>>();
        let price = self.price.lock().expect("formation price lock");
        for class in [FormationClass::Kept, FormationClass::Compiled] {
            let calls = formatives
                .iter()
                .filter(|formative| formative.0 == class)
                .collect::<Vec<_>>();
            if calls.is_empty() {
                continue;
            }
            let in_turn = calls.len().div_ceil(threads) as f64 / calls.len() as f64;
            let seconds = calls
                .iter()
                .map(|formative| price.of(**formative, &toolchain))
                .sum::<Option<f64>>();
            if seconds.is_some() || include_unpriced_kept || class == FormationClass::Compiled {
                quote.add(seconds.map(|seconds| seconds * in_turn), 1);
            }
        }
        quote
    }

    /// The compile of `formables`, each classed as it is priced, to run on
    /// any thread; none when they are none.
    fn forming(&self, formables: Vec<Formable>) -> Option<Forming> {
        (!formables.is_empty()).then(|| Forming {
            charges: self.charges.clone(),
            module: Arc::clone(self.module),
            entry: self.entry,
            logical: self.logical.clone(),
            bindings: self.bindings.clone(),
            default: self.default.clone(),
            cpu: self.cpu,
            implementation: self.implementation.implementation().clone(),
            served: self.served.to_vec(),
            work: formables
                .into_iter()
                .map(|formable| {
                    let rendered = self.rendered(&formable);
                    (formable, rendered)
                })
                .collect(),
        })
    }
}

fn point_shapes(
    device: &Arc<DeviceInner>,
    logical: &LogicalEntry,
    points: &[PreparedPoint<'_>],
) -> Result<Vec<PointShape>, TuneError> {
    let contract = InvocationContract::compile_entry(logical);
    points
        .iter()
        .map(|point| {
            let mut shape = None;
            for args in point.rotation() {
                let values = validate_invocation(&contract, device.kind.identity(), &args.values())
                    .map_err(|error| {
                        TuneError::DefaultUnusable(Exclusion::Execution(error.to_string()))
                    })?;
                let dimensions = logical
                    .schema()
                    .dimensions()
                    .iter()
                    .map(|dimension| {
                        match values.get(dimension.symbol) {
                            Some(SymbolValue::Nat(value)) => u64::try_from(value).ok(),
                            _ => None,
                        }
                        .map(|value| (dimension.name.clone(), value))
                        .ok_or_else(|| {
                            TuneError::Declaration(format!(
                                "tuning point `{}` has no value for dimension `{}`",
                                point.label, dimension.name,
                            ))
                        })
                    })
                    .collect::<Result<BTreeMap<_, _>, _>>()?;
                if shape.as_ref().is_some_and(|first| first != &dimensions) {
                    return Err(TuneError::Declaration(format!(
                        "tuning point `{}` rotates across different dimensions",
                        point.label,
                    )));
                }
                shape = Some(dimensions);
            }
            Ok(PointShape {
                label: point.label.clone(),
                dimensions: shape.expect("checked nonempty point rotation"),
            })
        })
        .collect()
}

fn launch_key(
    implementation: &NativeImplementation,
    boundary: &[plan::ParameterAddress],
    working: Vec<usize>,
    specialization: &NativeSpecialization,
) -> LaunchKey {
    let mut values = BTreeMap::new();
    for parameter in &implementation.params {
        let owners = match parameter.role {
            seismic_lang::checked::NativeParameterRole::Workers { launch } => {
                vec![launch as usize]
            }
            seismic_lang::checked::NativeParameterRole::Declared
            | seismic_lang::checked::NativeParameterRole::Tier => implementation
                .launches
                .iter()
                .enumerate()
                .filter_map(|(ordinal, launch)| {
                    launch
                        .parameters()
                        .contains(&parameter.name)
                        .then_some(ordinal)
                })
                .collect::<Vec<_>>(),
        };
        // Only condition-only boundaries are represented fully by the active
        // launch set. Other ownerless entry parameters conservatively affect
        // every launch because a source may read them.
        if !boundary.iter().any(|address| {
            matches!(address,
            plan::ParameterAddress::Entry(name) if name == &parameter.name)
        }) && (owners.is_empty() || owners.iter().any(|ordinal| working.contains(ordinal)))
        {
            values.insert(
                parameter.name.clone(),
                specialization
                    .param(&parameter.name)
                    .expect("admissible specialization values the entry parameter"),
            );
        }
    }
    for ((launch, name), value) in specialization.launch_params() {
        if working.contains(launch) {
            values.insert(format!("@{launch}:{name}"), *value);
        }
    }
    LaunchKey {
        launches: working,
        values,
    }
}

/// The key of a point as the unit's programs are formed: what a
/// configuration's measurement there depends on.
type Key<'k> = &'k dyn Fn(Vec<usize>, &NativeSpecialization) -> LaunchKey;

/// A challenger formed, with what its comparison with the served choice
/// has shown before this session.
struct Candidate {
    specialization: NativeSpecialization,
    kernel: Arc<NativePrepared>,
    evidence: Tally,
}

/// The served choice as a session samples it beside its challengers: its
/// kernel, and its time at every timed point in the unit's canonical units
/// ([`Matched`]).
struct Incumbent<'s> {
    specialization: &'s NativeSpecialization,
    kernel: &'s Arc<NativePrepared>,
    points: &'s [PointMeasurement],
}

/// Shared sustained clock slot for a device across all tuning units in a load.
type ClockSlot = Rc<std::cell::RefCell<Option<Arc<Clock<CallError>>>>>;

/// Return the shared clock slot for `device`, creating one if no unit on
/// `device` currently holds one. Stored via `Weak` so the clock (and its
/// device gauge) is freed as soon as all tuning units on `device` are dropped.
fn shared_clock(device: &Arc<DeviceInner>) -> ClockSlot {
    thread_local! {
        static DEVICE_CLOCKS: std::cell::RefCell<
            HashMap<usize, std::rc::Weak<std::cell::RefCell<Option<Arc<Clock<CallError>>>>>>,
        > = std::cell::RefCell::new(HashMap::new());
    }
    DEVICE_CLOCKS.with(|map| {
        let mut guard = map.borrow_mut();
        guard.retain(|_, weak| weak.strong_count() > 0);
        let key = Arc::as_ptr(device) as usize;
        if let Some(slot) = guard.get(&key).and_then(std::rc::Weak::upgrade) {
            return slot;
        }
        let slot = Rc::new(std::cell::RefCell::new(None));
        guard.insert(key, Rc::downgrade(&slot));
        slot
    })
}

/// What a session of matched rounds is run with.
struct Matching<'s> {
    deadline: Deadline,
    settings: &'s SearchSettings,
    min_sample_seconds: f64,
    /// How the unit's rounds have come out: what its sessions are priced
    /// by.
    rates: &'s mut Rates,
    shuffle: &'s mut Shuffle,
    /// The device's sustained clock, shared by the load's units on the same
    /// device from the first session ([`Clock`]).
    clock: &'s ClockSlot,
    /// What the unit's witnesses and rounds have cost and how often each
    /// ended a challenger: the order its challengers' tests are taken in.
    sequence: &'s mut Sequence,
}

/// Bring the device of `placed`'s slots to its sustained clock for the
/// session that follows at once, with the clock held in `held`:
/// `placed`'s first slot's when the device holds none yet ([`Clock::hold`]).
fn raise(
    held: &ClockSlot,
    placed: &[PointTiming],
    settings: &SearchSettings,
    min_sample_seconds: f64,
    deadline: Deadline,
) -> Result<Option<Arc<Clock<CallError>>>, WorkError<CallError>> {
    let Some(first) = placed.first() else {
        return Ok(held.borrow().clone());
    };
    // The device's state is asked the evidence a lead is.
    let clock = {
        let mut guard = held.borrow_mut();
        Clock::hold(
            &mut *guard,
            first.slot(),
            min_sample_seconds,
            settings.error_rate,
        )?
    };
    warm(&clock, placed, deadline)?;
    Ok(Some(clock))
}

/// What a challenger new to the unit takes at the timed points besides its
/// rounds, in the order its two tests are taken ([`Sequence`]): each a
/// class of the unit, observed as one challenger's host seconds over every
/// timed point.
#[derive(Clone, Copy, Debug, Default)]
struct Admission {
    /// Witnessed first: placing it at every timed point, the reference
    /// where it is not yet observed, its witnesses, their readback and
    /// comparison.
    witnessed_first: Observed,
    /// Timed first and left ahead by its rounds: its witnesses at every
    /// timed point after them, in a pass of their own.
    witnessed_after: Observed,
}

impl Admission {
    /// The price of one challenger's witnesses in a pass after its rounds.
    /// The class is observed only when rounds leave a challenger ahead, so
    /// a unit whose challengers are timed first and never lead never
    /// observes it; until it does, the class is priced by the unit's
    /// nearest one, an admission witnessed first: the same witnesses at the
    /// same points, with the placement besides. Left without a price it was
    /// one unknown in every piece of such a unit, each taken as the longest
    /// operation of any kind in the load: eleven pieces in a row of one
    /// unit, quoted 0.05 to 0.37 s, each carried it.
    fn after(&self) -> Option<f64> {
        self.witnessed_after
            .price()
            .or_else(|| self.witnessed_first.price())
    }

    /// The price of what `challengers` new challengers take here in one
    /// session, in the order `sequence` gives. Witnessed first, each is
    /// one admission of that class. Timed first, each is placed at every
    /// timed point as any kernel is (`placements`: each point's placement
    /// class), and witnessed after the rounds only if they leave it ahead:
    /// how many will be is not known before the rounds run, and those
    /// witnesses are priced at their expected number
    /// ([`Sequence::ahead`]).
    fn quote(&self, sequence: &Sequence, placements: &[Option<f64>], challengers: usize) -> Quote {
        let mut quote = Quote::default();
        if !sequence.timed_first() {
            quote.add(self.witnessed_first.price(), challengers);
            return quote;
        }
        for placement in placements {
            quote.add(*placement, challengers);
        }
        quote.expect(self.after(), challengers as f64 * sequence.ahead());
        quote
    }

    /// The price of the session that may resolve the lead of a challenger
    /// measured before, placed again beside the served choice. `points`:
    /// each timed point's classes, and whether the two run different work
    /// there. The served choice is placed where they do, and both are
    /// sampled there: a calibrating pass, and the `rounds` expected of the
    /// session; none before the unit ran a session of this class, one
    /// operation it has not seen.
    ///
    /// A leader `witnessed` at every timed point is placed there as any
    /// kernel is. One that is not (timed first, it took no rounds or was
    /// not left ahead by them) is witnessed in this session before its
    /// rounds, as a challenger witnessed first is: one admission of that
    /// class, its placement at every timed point within it.
    fn conversion(
        &self,
        points: &[(PointPrices, bool)],
        witnessed: bool,
        rounds: Option<f64>,
    ) -> Quote {
        let mut quote = Quote::default();
        quote.add(None, usize::from(rounds.is_none()));
        quote.add(self.witnessed_first.price(), usize::from(!witnessed));
        for (prices, apart) in points {
            let apart = usize::from(*apart);
            quote.add(prices.placement.price(), usize::from(witnessed) + apart);
            quote.add(prices.sample.price(), 2 * apart);
            if let Some(rounds) = rounds {
                quote.expect(prices.sample.price(), 2. * apart as f64 * rounds);
            }
        }
        quote
    }
}

/// One challenger's part of a session.
struct Pairing {
    /// Each point it is sampled at: its slot there, and `w_p · I_p`, the
    /// point's demand times the incumbent's canonical time there. The
    /// incumbent's slot at the point is the slot's partner.
    terms: Vec<(usize, f64)>,
    /// `Σ w_p · τ_p` over the points where it runs other work than the
    /// incumbent and is not sampled here: their measurements are reused
    /// from earlier sessions.
    reused: f64,
    /// `Σ w_p · I_p` over every point where it runs other work than the
    /// incumbent: what its cost there is compared with.
    incumbent: f64,
    /// Whether its rounds are evidence: every point that tells it from the
    /// incumbent is sampled in each. A round that reads a measurement
    /// reused from another session repeats that measurement's error in
    /// every round; such rounds estimate its cost and resolve nothing.
    complete: bool,
    evidence: Tally,
    /// The rounds it is still admitted, and those it has taken.
    admitted: u32,
    taken: u32,
    /// Whether every round it took here was ahead: it could be served.
    ahead: bool,
}

/// The rounds of a session that compares challengers with the served
/// choice ([`super::sampling`]). A round samples, at every point where a
/// challenger still in the session runs other work than the incumbent, that
/// challenger's slot and the incumbent's: the incumbent once at a point,
/// however many challengers are sampled there, and nowhere else.
///
/// What a round yields at a point is the ratio of the two samples, and a
/// challenger's time there is recorded as the median of its ratios times
/// the incumbent's recorded time. The defaults' own measurement is the
/// unit of that chain, so every recorded time of a unit is in one unit,
/// its *canonical* one, whatever state the device was in when each
/// configuration was sampled and whichever choice was served then: a
/// challenger measured beside the third choice served is `ratio₃ × ratio₂ ×
/// ratio₁ × default`. Each link carries the spread of one median of
/// ratios, and holds only between sessions read at one device state: every
/// session is read at the device's sustained clock ([`Clock`]),
/// where the same point and key read in two sessions of one load agreed to
/// 1.3% at the median and 9.5% at the 90th percentile (Qwen3.5-4B on an M4
/// Pro, 2026-10-10; 4.3% and 49% before sessions were raised), so costs measured beside different choices compare within the links
/// between them, and a lead over the served choice is never taken from
/// that comparison: it is resolved in rounds beside the choice itself.
struct Matched<'s> {
    settings: &'s SearchSettings,
    /// By slot: the incumbent's slot at a challenger slot's point; none for
    /// an incumbent's own slot.
    partner: Vec<Option<usize>>,
    /// By slot: the ratio of each round it was sampled in.
    ratios: Vec<Vec<f64>>,
    pairings: Vec<Pairing>,
}

impl Matched<'_> {
    /// `slot`'s sample failed: the challengers sampled there, or beside it,
    /// leave the session. Which they were.
    fn fail(&mut self, slot: usize) -> Vec<usize> {
        let mut left = Vec::new();
        for (index, pairing) in self.pairings.iter_mut().enumerate() {
            let sampled = pairing
                .terms
                .iter()
                .any(|(term, _)| *term == slot || self.partner[*term] == Some(slot));
            if sampled && pairing.admitted > 0 {
                pairing.admitted = 0;
                left.push(index);
            }
        }
        left
    }

    /// The time of the challenger slot `slot` relative to the incumbent's
    /// at its point: the median of its rounds' ratios, and their median
    /// absolute deviation.
    fn ratio(&self, slot: usize) -> (f64, f64) {
        let ratios = &self.ratios[slot];
        let center = median(ratios);
        (
            center,
            median_of(ratios.iter().map(|ratio| (ratio - center).abs()).collect()),
        )
    }
}

impl Rounds for Matched<'_> {
    /// By point: the incumbent's slot there and the slots of the
    /// challengers still in the session that are sampled beside it.
    fn next(&mut self) -> Vec<Vec<usize>> {
        let mut groups = BTreeMap::<usize, BTreeSet<usize>>::new();
        for pairing in self.pairings.iter().filter(|pairing| pairing.admitted > 0) {
            for (slot, _) in &pairing.terms {
                let beside = self.partner[*slot].expect("a challenger's slot has a partner");
                groups.entry(beside).or_default().insert(*slot);
            }
        }
        groups
            .into_iter()
            .map(|(beside, slots)| std::iter::once(beside).chain(slots).collect())
            .collect()
    }

    fn sampled(&mut self, round: &[(usize, f64)]) {
        let mut seconds = vec![None; self.partner.len()];
        for (slot, sample) in round {
            seconds[*slot] = Some(*sample);
        }
        let mut current = vec![None; self.partner.len()];
        for (slot, sample) in round {
            if let Some(partner) = self.partner[*slot] {
                let ratio = sample / seconds[partner].expect("a round samples a slot's partner");
                self.ratios[*slot].push(ratio);
                current[*slot] = Some(ratio);
            }
        }
        let error_rate = self.settings.error_rate;
        for pairing in self
            .pairings
            .iter_mut()
            .filter(|pairing| pairing.admitted > 0)
        {
            let cost = pairing
                .terms
                .iter()
                .map(|(slot, weight)| weight * current[*slot].expect("a round samples its slots"))
                .sum::<f64>()
                + pairing.reused;
            let difference = cost - pairing.incumbent;
            pairing.taken += 1;
            pairing.ahead &= difference < 0.;
            if !pairing.complete {
                // One round estimates its cost.
                pairing.admitted = 0;
                continue;
            }
            pairing.evidence.observe(difference);
            // Its part ends when it is resolved, and with its first round
            // that is not ahead: no round it was admitted can then make it
            // lead.
            pairing.admitted = if difference < 0. && pairing.evidence.verdict(error_rate).is_none()
            {
                pairing.admitted - 1
            } else {
                0
            };
        }
    }
}

/// A challenger as a session measured it: its time at every timed point in
/// the unit's canonical units, and what its comparison with the served
/// choice has shown.
type Compared = (Vec<PointMeasurement>, Tally);

/// Measure `candidates` beside `incumbent` in one session of matched rounds
/// ([`Matched`]). Each starts at `baseline`, the measurement of what it is
/// a change of, and is placed and admitted at every timed point. At a point
/// where the launches in `affected_launches` work (every point when none
/// are named), a point and key measured before is reused from `cache`, and
/// one never measured is sampled, once for all the candidates that run it.
/// Without a cache nothing is reused: every point that tells a candidate
/// from the incumbent is sampled. A failing candidate leaves the session;
/// the others finish their rounds.
///
/// A challenger new to the unit takes its two tests in the order the
/// unit's observations give ([`Sequence`]). Witnessed first, it is admitted
/// at every timed point as it is placed, and one the requirement refuses
/// is never sampled. Timed first, it is placed and sampled unwitnessed,
/// and witnessed after the rounds only if they left it ahead of the served
/// choice: a challenger that could be served. Either way no challenger
/// leaves here ahead without having been admitted at every timed point,
/// and one placed again for more rounds (`admission` none) is witnessed
/// where it has not been before its rounds: nothing is promoted on rounds
/// alone.
#[allow(clippy::too_many_arguments)]
fn measure_matched(
    key: Key<'_>,
    candidates: &[Candidate],
    incumbent: &Incumbent<'_>,
    points: &[PreparedPoint<'_>],
    matching: Matching<'_>,
    affected_launches: Option<&[usize]>,
    baseline: &[PointMeasurement],
    cache: Option<&mut BTreeMap<(usize, LaunchKey), PointMeasurement>>,
    outputs: &mut OutputPool,
    // The classes a challenger new to the unit is observed in at the timed
    // points; none for one measured before, placed again.
    admission: Option<&mut Admission>,
) -> Vec<Result<Option<Compared>, Exclusion>> {
    let mut cache = cache;
    let mut admission = admission;
    let minimum = matching.min_sample_seconds;
    let mut measured = vec![baseline.to_vec(); candidates.len()];
    let mut failures = vec![None; candidates.len()];
    let mut pending = vec![false; candidates.len()];
    let mut placed = Vec::new();
    // By slot: its point, its key and, for a challenger's slot, the
    // candidates it measures. Candidates that run the same launches with
    // the same values at a point run the same work there: one slot serves
    // all of them.
    let mut slots: Vec<(usize, LaunchKey, Vec<usize>)> = Vec::new();
    let mut slot_by_key: BTreeMap<(usize, LaunchKey), usize> = BTreeMap::new();
    let mut sampled = vec![Vec::new(); candidates.len()];
    let timed_first = admission.is_some() && matching.sequence.timed_first();
    for (candidate, formed) in candidates.iter().enumerate() {
        if matching.deadline.expired() {
            pending[candidate] = true;
            continue;
        }
        let mut candidate_placed = Vec::new();
        let mut candidate_slots = Vec::new();
        let admitting = Instant::now();
        for (point, workload) in points.iter().enumerate() {
            let mut timing = match outputs.timing(
                &formed.kernel,
                &workload.label,
                workload.workload_rotation(),
                workload.copies(),
            ) {
                Ok(timing) => timing,
                Err(error) => {
                    failures[candidate] = Some(measurement_failure(points, point, error));
                    break;
                }
            };
            let admitted = if timed_first {
                workload.price_before(&mut timing, matching.deadline)
            } else {
                workload.admit_before(
                    Some(&mut timing),
                    &formed.kernel,
                    &|working| key(working, &formed.specialization),
                    matching.deadline,
                )
            };
            if let Err(error) = admitted {
                match error {
                    WorkError::Failed(error) => failures[candidate] = Some(error),
                    WorkError::Expired => pending[candidate] = true,
                }
                break;
            }
            let working = timing.working_launches();
            let affected = affected_launches.is_none_or(|launches| {
                launches.iter().any(|launch| {
                    working.contains(launch) || baseline[point].key.launches.contains(launch)
                })
            });
            if !affected {
                continue;
            }
            let key = key(working, &formed.specialization);
            if key == incumbent.points[point].key {
                // The incumbent's own work there: its time is the
                // incumbent's.
                measured[candidate][point] = incumbent.points[point].clone();
            } else if let Some(cached) = cache
                .as_ref()
                .and_then(|cache| cache.get(&(point, key.clone())))
            {
                measured[candidate][point] = cached.clone();
            } else {
                candidate_slots.push((point, key));
                candidate_placed.push(timing);
            }
        }
        if let Some(admission) = admission.as_deref_mut() {
            // Timed first, this was its placement alone: an observation of
            // each point's placement class, made as it was placed.
            if !timed_first {
                let seconds = admitting.elapsed().as_secs_f64();
                admission.witnessed_first.observe(seconds);
                matching.sequence.witnessed(
                    seconds,
                    !matches!(failures[candidate], Some(Exclusion::Validation { .. })),
                );
            }
        }
        if failures[candidate].is_none() && !pending[candidate] {
            for (timing, (point, key)) in candidate_placed.into_iter().zip(candidate_slots) {
                let slot = match slot_by_key.get(&(point, key.clone())) {
                    Some(&slot) => slot,
                    None => {
                        slot_by_key.insert((point, key.clone()), slots.len());
                        slots.push((point, key, Vec::new()));
                        placed.push(timing);
                        slots.len() - 1
                    }
                };
                slots[slot].2.push(candidate);
                sampled[candidate].push(slot);
            }
        }
    }
    // The incumbent, placed at each point a challenger is sampled at.
    let mut partner = vec![None; slots.len()];
    let mut incumbent_slots = BTreeMap::<usize, usize>::new();
    for slot in 0..slots.len() {
        let point = slots[slot].0;
        if let Some(&beside) = incumbent_slots.get(&point) {
            partner[slot] = Some(beside);
            continue;
        }
        let workload = &points[point];
        if matching.deadline.expired() {
            for &candidate in &slots[slot].2 {
                pending[candidate] = true;
            }
            continue;
        }
        let beside = outputs.timing(
            incumbent.kernel,
            &workload.label,
            workload.workload_rotation(),
            workload.copies(),
        )
        .map_err(|error| WorkError::Failed(measurement_failure(points, point, error)))
        .and_then(|mut timing| {
            // Its admission stands: only its placement is repeated.
            workload.admit_before(
                Some(&mut timing),
                incumbent.kernel,
                &|working| key(working, incumbent.specialization),
                matching.deadline,
            )?;
            Ok(timing)
        });
        match beside {
            Ok(timing) => {
                incumbent_slots.insert(point, placed.len());
                partner[slot] = Some(placed.len());
                partner.push(None);
                placed.push(timing);
            }
            // Nothing is compared where the served choice cannot be
            // sampled.
            Err(exclusion) => {
                for &candidate in &slots[slot].2 {
                    match &exclusion {
                        WorkError::Failed(exclusion) => {
                            failures[candidate].get_or_insert(exclusion.clone());
                        }
                        WorkError::Expired => pending[candidate] = true,
                    }
                }
            }
        }
    }
    let weights = points.iter().map(|point| point.weight).collect::<Vec<_>>();
    let pairings = (0..candidates.len())
        .map(|candidate| {
            let canonical = |point: usize| weights[point] * incumbent.points[point].median_seconds;
            let terms = sampled[candidate]
                .iter()
                .map(|slot| (*slot, canonical(slots[*slot].0)))
                .collect::<Vec<_>>();
            let fresh = |point: usize| {
                sampled[candidate]
                    .iter()
                    .any(|slot| slots[*slot].0 == point)
            };
            let apart = (0..points.len())
                .filter(|point| measured[candidate][*point].key != incumbent.points[*point].key)
                .filter(|point| !fresh(*point))
                .collect::<Vec<_>>();
            let evidence = candidates[candidate].evidence;
            let complete = apart.is_empty();
            Pairing {
                reused: apart
                    .iter()
                    .map(|point| weights[*point] * measured[candidate][*point].median_seconds)
                    .sum(),
                incumbent: terms.iter().map(|(_, weight)| weight).sum::<f64>()
                    + apart.iter().map(|point| canonical(*point)).sum::<f64>(),
                complete,
                evidence,
                admitted: if failures[candidate].is_some() || pending[candidate] || terms.is_empty()
                {
                    0
                } else if complete {
                    evidence.fewest(matching.settings.error_rate)
                } else {
                    1
                },
                taken: 0,
                ahead: true,
                terms,
            }
        })
        .collect();
    let mut rounds = Matched {
        settings: matching.settings,
        ratios: vec![Vec::new(); partner.len()],
        partner,
        pairings,
    };
    // Every placement is done: from here to the session's last sample the
    // device is given nothing but the session's work. A device that cannot
    // be raised samples nothing.
    let sampling = Instant::now();
    let clock = match raise(
        matching.clock,
        &placed,
        matching.settings,
        minimum,
        matching.deadline,
    ) {
        Ok(clock) => clock,
        Err(error) => {
            if let WorkError::Failed(error) = error {
                let exclusion = Exclusion::measuring("device clock".into(), error);
                for (failure, pairing) in failures.iter_mut().zip(&mut rounds.pairings) {
                    failure.get_or_insert(exclusion.clone());
                    pairing.admitted = 0;
                }
            }
            matching.clock.borrow().clone()
        }
    };
    while let Err(failure) = sample(
        &mut placed,
        minimum,
        &mut rounds,
        matching.shuffle,
        clock.as_deref(),
        matching.deadline,
    ) {
        let error = match failure.error {
            WorkError::Expired => break,
            WorkError::Failed(error) => error,
        };
        let exclusion = measurement_failure(
            points,
            slots.get(failure.slot).map_or_else(
                || incumbent_point(&incumbent_slots, failure.slot),
                |slot| slot.0,
            ),
            error,
        );
        for candidate in rounds.fail(failure.slot) {
            failures[candidate] = Some(exclusion.clone());
        }
    }
    // What a challenger's part of the rounds took: the session's, shared
    // among the challengers it sampled.
    let took = rounds
        .pairings
        .iter()
        .filter(|pairing| pairing.taken > 0)
        .count();
    let each = sampling.elapsed().as_secs_f64() / took.max(1) as f64;
    for (failure, pairing) in failures.iter().zip(&rounds.pairings) {
        if admission.is_some() && pairing.taken > 0 && failure.is_none() {
            matching.sequence.compared(each, pairing.ahead);
        }
    }
    // Timed first, the challengers the rounds left ahead are witnessed
    // now, at every timed point: each in a cleared pass of its own.
    if timed_first {
        for (candidate, formed) in candidates.iter().enumerate() {
            let pairing = &rounds.pairings[candidate];
            if failures[candidate].is_some() || pairing.taken == 0 || !pairing.ahead {
                continue;
            }
            let witnessing = Instant::now();
            let admitted = points.iter().try_for_each(|workload| {
                workload.admit_before(
                    None,
                    &formed.kernel,
                    &|working| key(working, &formed.specialization),
                    matching.deadline,
                )
            });
            let seconds = witnessing.elapsed().as_secs_f64();
            if let Some(admission) = admission.as_deref_mut() {
                admission.witnessed_after.observe(seconds);
            }
            matching.sequence.witnessed(
                seconds,
                !matches!(
                    admitted,
                    Err(WorkError::Failed(Exclusion::Validation { .. }))
                ),
            );
            if let Err(exclusion) = admitted {
                match exclusion {
                    WorkError::Failed(exclusion) => failures[candidate] = Some(exclusion),
                    WorkError::Expired => pending[candidate] = true,
                }
            }
        }
    }
    for (slot, (point, key, measuring)) in slots.into_iter().enumerate() {
        if rounds.ratios[slot].is_empty() {
            continue;
        }
        let (ratio, deviation) = rounds.ratio(slot);
        let beside = incumbent.points[point].median_seconds;
        let result = PointMeasurement {
            median_seconds: beside * ratio,
            deviation_seconds: beside * deviation,
            ..point_measurement(&points[point].label, key.clone(), &placed[slot])
        };
        if let Some(cache) = cache.as_deref_mut() {
            cache.insert((point, key), result.clone());
        }
        for candidate in measuring {
            measured[candidate][point] = result.clone();
        }
    }
    // What each session took of a comparison is its class's observation.
    for (candidate, pairing) in candidates.iter().zip(&rounds.pairings) {
        if pairing.complete && pairing.taken > 0 {
            matching.rates.observe(&candidate.evidence, pairing.taken);
        }
    }
    measured
        .into_iter()
        .zip(failures)
        .zip(rounds.pairings)
        .zip(pending)
        .map(|(((measured, failure), pairing), pending)| {
            failure.map_or_else(
                || {
                    Ok(
                        (!pending && (pairing.terms.is_empty() || pairing.taken > 0))
                            .then_some((measured, pairing.evidence)),
                    )
                },
                Err,
            )
        })
        .collect()
}

/// The point of the incumbent's slot `slot`.
fn incumbent_point(incumbent_slots: &BTreeMap<usize, usize>, slot: usize) -> usize {
    *incumbent_slots
        .iter()
        .find(|(_, placed)| **placed == slot)
        .expect("a slot is a challenger's or the incumbent's")
        .0
}

fn measurement_failure(points: &[PreparedPoint<'_>], point: usize, error: CallError) -> Exclusion {
    Exclusion::measuring(points[point].label.clone(), error)
}

/// Which parameters each launch reads, as the declaration names them: those
/// its `when` condition, groups, group extent or shared bytes read, and on
/// CPU its participant count. A parameter no launch names (read only by
/// scratch sizes or the source, or the CPU tier) is taken to change every
/// launch.
struct Influence {
    launches: Vec<Vec<String>>,
    everywhere: Vec<String>,
}

impl Influence {
    fn of(implementation: &NativeImplementation) -> Self {
        let launches = (0..implementation.launches.len())
            .map(|launch| implementation.launch_parameters(launch))
            .collect::<Vec<_>>();
        let everywhere = implementation
            .params
            .iter()
            .map(|parameter| parameter.name.clone())
            .filter(|name| !launches.iter().any(|read| read.contains(name)))
            .collect();
        Self {
            launches,
            everywhere,
        }
    }

    /// The key of a point where the launches `working` do work, for a
    /// configuration with parameter `values`.
    fn key(&self, working: Vec<usize>, values: &ParameterValues) -> LaunchKey {
        let values = values
            .iter()
            .filter(|(name, _)| {
                self.everywhere.contains(name)
                    || working
                        .iter()
                        .any(|launch| self.launches[*launch].contains(name))
            })
            .map(|(name, value)| (name.clone(), *value))
            .collect();
        LaunchKey {
            launches: working,
            values,
        }
    }
}

/// How a unit's points are keyed, which follows how its programs are
/// formed. Launches formed separately each receive the parameters their
/// declaration says they read, and a parameter that only chooses which
/// launch serves is told by the launches that work ([`launch_key`]). A
/// program formed whole hands every entry parameter to its source, so a
/// parameter counts wherever a working launch names it, a launch's
/// condition included ([`Influence`]).
enum Keying {
    /// With the plan's boundary parameters.
    Launches(Vec<plan::ParameterAddress>),
    Whole(Influence),
}

impl Keying {
    /// How a survey keys `implementation`'s points: by the launches that
    /// work and the parameters they read, launch-scoped ones included,
    /// every entry parameter told apart (no boundary).
    fn of(implementation: &NativeImplementation) -> Self {
        if implementation.launch_scoped() {
            Self::Launches(Vec::new())
        } else {
            Self::Whole(Influence::of(implementation))
        }
    }

    /// The key of `specialization` at a point where the launches `working`
    /// do work.
    fn key(
        &self,
        implementation: &NativeImplementation,
        working: Vec<usize>,
        specialization: &NativeSpecialization,
    ) -> LaunchKey {
        match self {
            Self::Launches(boundary) => {
                launch_key(implementation, boundary, working, specialization)
            }
            Self::Whole(influence) => influence.key(working, specialization.params()),
        }
    }
}

/// The declared domain of a unit: the checked declaration admits its
/// configurations, and a change is forecast to run the launches the
/// configuration it changes ran.
struct Declared<'s> {
    implementation: &'s OnDevice,
    keying: &'s Keying,
}

impl plan::Domain for Declared<'_> {
    fn place(
        &self,
        base: &NativeSpecialization,
        parameters: &[plan::ParameterAddress],
        values: &[u64],
    ) -> Result<Option<NativeSpecialization>, plan::PlanError> {
        plan::TuningPartition::place(self.implementation, base, parameters, values)
    }

    fn nearest(
        &self,
        base: &NativeSpecialization,
        parameters: &[plan::ParameterAddress],
        values: &[u64],
    ) -> Result<Option<NativeSpecialization>, plan::PlanError> {
        plan::TuningPartition::nearest(self.implementation, base, parameters, values)
    }

    fn admissible(
        &self,
        base: &NativeSpecialization,
        parameters: &[plan::ParameterAddress],
        after: Option<&[u64]>,
        limit: usize,
    ) -> Result<Vec<Vec<u64>>, plan::PlanError> {
        plan::TuningPartition::admissible(self.implementation, base, parameters, after, limit)
    }

    fn forecast(
        &self,
        _point: usize,
        baseline: &LaunchKey,
        specialization: &NativeSpecialization,
    ) -> LaunchKey {
        self.keying.key(
            self.implementation,
            baseline.launches.clone(),
            specialization,
        )
    }
}

/// A configuration placed at every point, keyed.
struct Placed<'a> {
    timings: Vec<PointTiming<'a>>,
    keys: Vec<LaunchKey>,
}

/// Place `kernel`'s calls at every point and key them.
fn place<'a>(
    kernel: &Arc<NativePrepared>,
    points: &[PreparedPoint<'a>],
    keyed: &dyn Fn(Vec<usize>) -> LaunchKey,
    outputs: &mut OutputPool,
    // A challenger is admitted, and its admission observed in its unit's
    // class; the defaults (none) are the reference.
    admission: Option<&mut Observed>,
    // Whether a challenger its unit's requirement does not admit is
    // excluded here; a survey measures it all the same.
    gated: bool,
    deadline: Deadline,
) -> Result<Placed<'a>, WorkError<Exclusion>> {
    let began = Instant::now();
    let qualify = admission.is_some();
    let timings = (|| -> Result<Vec<PointTiming<'a>>, WorkError<Exclusion>> {
        let mut timings = points
            .iter()
            .enumerate()
            .map(
                |(index, point)| -> Result<PointTiming<'a>, WorkError<Exclusion>> {
                    deadline.check(Duration::ZERO)?;
                    Ok(outputs.timing(
                        kernel,
                        &point.label,
                        point.workload_rotation(),
                        point.copies(),
                    )
                    .map_err(|error| measurement_failure(points, index, error))?)
                },
            )
            .collect::<Result<Vec<_>, _>>()?;
        for (point, timing) in points.iter().zip(&mut timings) {
            if !qualify {
                if point.is_reference(timing.prepared()) {
                    point.price_before(timing, deadline)?;
                    // The reference's first run is retained as the reference here.
                    point.retain_default(timing, deadline)?;
                } else {
                    // Default differs from the validation reference: validate
                    // default against the reference oracle on its first pass.
                    let kernel = timing.prepared().clone();
                    point.admit_before(Some(timing), &kernel, &keyed, deadline)?;
                }
                continue;
            }
            let kernel = timing.prepared().clone();
            if gated {
                point.admit_before(Some(timing), &kernel, &keyed, deadline)?;
            } else {
                point.observe_before(Some(timing), &kernel, &keyed, deadline)?;
            }
        }
        Ok(timings)
    })();
    if let Some(admission) = admission {
        admission.observe(began.elapsed().as_secs_f64());
    }
    let timings = timings?;
    let keys = timings
        .iter()
        .map(|timing| keyed(timing.working_launches()))
        .collect();
    Ok(Placed { timings, keys })
}

/// How each point of a measurement is sampled: `samples` times, each sample
/// at least `min_sample_seconds` of device time.
struct Sampling {
    samples: usize,
    min_sample_seconds: f64,
}

/// Measures configurations at the tuning points, once per point and key.
struct PointSurveyor {
    /// How a point is keyed: by the launches that work and the parameters
    /// they read, launch-scoped ones included, as the unit's search keys its
    /// own (a survey keys by every entry parameter: no boundary).
    keying: Keying,
    /// Every point measured so far, by point label and key.
    measured: HashMap<(String, LaunchKey), PointMeasurement>,
    outputs: OutputPool,
    /// Whether a challenger its unit's requirement does not admit is
    /// excluded before it is timed: always, but in a survey, which records
    /// every configuration's measurements and timing whatever its verdict.
    gated: bool,
    shuffle: Shuffle,
    /// The device's sustained clock, held from the first session
    /// ([`Clock`]).
    clock: ClockSlot,
}

impl PointSurveyor {
    fn new(implementation: &NativeImplementation, gated: bool, charges: &Charges) -> Self {
        Self::with_clock(
            implementation,
            gated,
            charges,
            Rc::new(std::cell::RefCell::new(None)),
        )
    }

    fn with_clock(
        implementation: &NativeImplementation,
        gated: bool,
        charges: &Charges,
        clock: ClockSlot,
    ) -> Self {
        Self {
            keying: Keying::of(implementation),
            measured: HashMap::new(),
            outputs: OutputPool::new(charges.clone()),
            gated,
            shuffle: Shuffle::default(),
            clock,
        }
    }

    /// The measurement of `kernel` at every point: points whose key was
    /// measured before reuse that measurement, the others are sampled, on
    /// a device raised as a search with `settings` raises it.
    fn measure(
        &mut self,
        implementation: &NativeImplementation,
        kernel: &Arc<NativePrepared>,
        points: &[PreparedPoint<'_>],
        specialization: &NativeSpecialization,
        options: &Sampling,
        settings: &SearchSettings,
        admission: Option<&mut Observed>,
        deadline: Deadline,
    ) -> Result<Vec<PointMeasurement>, WorkError<Exclusion>> {
        let Placed { timings, keys } = place(
            kernel,
            points,
            &|working| self.keying.key(implementation, working, specialization),
            &mut self.outputs,
            admission,
            self.gated,
            deadline,
        )?;
        let (fresh, mut timings): (Vec<usize>, Vec<PointTiming>) = timings
            .into_iter()
            .enumerate()
            .filter(|(point, _)| {
                !self
                    .measured
                    .contains_key(&(points[*point].label.clone(), keys[*point].clone()))
            })
            .unzip();
        // Each point's own time, the count its caller named, at the
        // device's sustained clock.
        let clock_error = |error: CallError| Exclusion::measuring("device clock".into(), error);
        let clock = raise(
            &self.clock,
            &timings,
            settings,
            options.min_sample_seconds,
            deadline,
        )
        .map_err(|error| error.map(clock_error))?;
        sample(
            &mut timings,
            options.min_sample_seconds,
            &mut Counted::new(fresh.len(), options.samples),
            &mut self.shuffle,
            clock.as_deref(),
            deadline,
        )
        .map_err(|failure| {
            failure
                .error
                .map(|error| measurement_failure(points, fresh[failure.slot], error))
        })?;
        for (point, timing) in fresh.into_iter().zip(&timings) {
            let key = keys[point].clone();
            let measurement = point_measurement(&points[point].label, key.clone(), timing);
            self.measured
                .insert((points[point].label.clone(), key), measurement);
        }
        Ok(keys
            .into_iter()
            .enumerate()
            .map(|(point, key)| self.measured[&(points[point].label.clone(), key)].clone())
            .collect())
    }
}

/// Invocation demand: the shared expected elapsed-service objective.
struct Weighing {
    weights: Vec<f64>,
}

impl Weighing {
    fn of(points: &[PreparedPoint<'_>]) -> Self {
        Self {
            weights: points.iter().map(|point| point.weight).collect(),
        }
    }

    /// The cost of `measured` relative to the defaults' measurement at the
    /// same points.
    fn cost(&self, measured: &[PointMeasurement], reference: &[PointMeasurement]) -> Cost {
        Cost::relative(
            measured
                .iter()
                .map(|measurement| measurement.key.clone())
                .collect(),
            &self.weights,
            &medians(measured),
            &medians(reference),
        )
    }
}

fn medians(measured: &[PointMeasurement]) -> Vec<f64> {
    measured
        .iter()
        .map(|measurement| measurement.median_seconds)
        .collect()
}

/// How a measured configuration stands.
#[derive(Clone, Debug, PartialEq)]
enum ContenderStanding {
    /// Measured and admitted at the timed points; not yet through
    /// [`Stage::Promote`]. `against` is the choice it was compared with in
    /// matched rounds, and `evidence` is what those rounds have shown. A
    /// lead is one over that choice: rounds beside a choice since replaced
    /// say nothing of the one served now.
    Measured {
        against: Configuration,
        evidence: Tally,
    },
    /// Its comparison with a choice that was served resolved as a trail
    /// ([`Verdict::Trails`]): it is slower than that choice, and than any
    /// choice that replaced it.
    Trailing,
    /// Served now or earlier: the defaults, and every challenger promoted.
    Served,
}

/// A configuration measured and admitted at the timed points.
struct Contender {
    specialization: NativeSpecialization,
    /// The identity of its formed artifact.
    artifact: String,
    /// What its launches' programs use ([`NativePrepared::launch_programs`]).
    launches: Vec<Option<seismic_native_target::LaunchProgram>>,
    /// Its time at every timed point in the unit's canonical units
    /// ([`Matched`]), as last measured: in the session that first measured
    /// it, then in each session of its conversion.
    points: Vec<PointMeasurement>,
    /// Its measurement in the last session of its conversion, once it had
    /// one.
    confirmed: Vec<PointMeasurement>,
    /// Its cost relative to the defaults' measurement.
    cost: Cost,
    standing: ContenderStanding,
}

/// One configuration reached by the search, with how it was first formed
/// (for challengers) and its outcome.
struct Entry {
    formation: Option<FormationRecord>,
    outcome: EntryOutcome,
}

enum EntryOutcome {
    Contender(Contender),
    /// A configuration that could not be formed, run, admitted, re-formed
    /// for conversion, or qualified at every coverage witness.
    Excluded {
        artifact: Option<String>,
        launches: Vec<Option<seismic_native_target::LaunchProgram>>,
        exclusion: Exclusion,
    },
}

/// Every configuration a unit's search reached, and the choice it serves.
/// The served choice is always legal: the canonical defaults, or a
/// challenger whose lead over its predecessor was resolved and that was
/// covered.
struct Ledger {
    /// In the order reached.
    order: Vec<Configuration>,
    entries: BTreeMap<Configuration, Entry>,
    incumbent: Configuration,
    /// Every choice served, in turn: the defaults, then each promotion.
    served: Vec<Configuration>,
    /// Leaders that failed a coverage witness.
    failed: usize,
    /// How often a resolved comparison of a challenger with the served
    /// choice may be wrong.
    settings: SearchSettings,
    /// The measured challengers that lead the served choice as it stands,
    /// by their cost: those whose lead is resolved, by matched rounds
    /// beside that very choice ([`Verdict::Leads`]), and those whose lead
    /// is nominal, whose measured cost is below the choice's. A
    /// challenger is ranked when it is measured; all are ranked again only
    /// when what they are ranked against changes ([`Ledger::rerank`]): the
    /// served choice, a leader's measurement or the settings, each the
    /// work of a conversion.
    resolved: BTreeSet<(Gain, Configuration)>,
    nominal: BTreeSet<(Gain, Configuration)>,
    /// The formed kernels currently held on the device: the served choice's,
    /// and any challenger's that has not yet been released
    /// ([`Ledger::release`]). A configuration not present here owns nothing
    /// on the device; a later conversion forms it again.
    kernels: BTreeMap<Configuration, Arc<NativePrepared>>,
    /// Set once objective weights changed after challengers were already
    /// measured, so `best_for_expiry` compares every validated contender's
    /// rescored cost rather than locking in an earlier promotion.
    rescored: bool,
}

/// What a challenger gains on the served choice over the points that tell
/// them apart ([`Cost::gain_over`]), ordered best first.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Gain(f64);

impl Eq for Gain {}

impl PartialOrd for Gain {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Gain {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other.0.total_cmp(&self.0)
    }
}

impl Ledger {
    fn new(
        default: &NativeSpecialization,
        kernel: Arc<NativePrepared>,
        canonical: Vec<PointMeasurement>,
        cost: Cost,
        settings: SearchSettings,
    ) -> Self {
        let incumbent = Configuration::of(default);
        let artifact = kernel.artifact().0.clone();
        let launches = kernel.launch_programs();
        Self {
            settings,
            resolved: BTreeSet::new(),
            nominal: BTreeSet::new(),
            kernels: BTreeMap::from([(incumbent.clone(), kernel)]),
            order: vec![incumbent.clone()],
            entries: BTreeMap::from([(
                incumbent.clone(),
                Entry {
                    formation: None,
                    outcome: EntryOutcome::Contender(Contender {
                        specialization: default.clone(),
                        artifact,
                        launches,
                        points: canonical,
                        confirmed: Vec::new(),
                        cost,
                        standing: ContenderStanding::Served,
                    }),
                },
            )]),
            served: vec![incumbent.clone()],
            incumbent,
            failed: 0,
            rescored: false,
        }
    }

    fn contender(&self, configuration: &Configuration) -> &Contender {
        match &self.entries[configuration].outcome {
            EntryOutcome::Contender(contender) => contender,
            EntryOutcome::Excluded { .. } => {
                panic!("expected a contender, found an excluded configuration")
            }
        }
    }

    fn contender_mut(&mut self, configuration: &Configuration) -> &mut Contender {
        match &mut self
            .entries
            .get_mut(configuration)
            .expect("configuration is in the ledger")
            .outcome
        {
            EntryOutcome::Contender(contender) => contender,
            EntryOutcome::Excluded { .. } => {
                panic!("expected a contender, found an excluded configuration")
            }
        }
    }

    fn incumbent(&self) -> &Contender {
        self.contender(&self.incumbent)
    }

    /// Best already-measured, numerically-validated contender when optional
    /// work stops early (e.g. budget expiry): prefers the top statistically
    /// leading challenger (`resolved`) whose validation evidence is complete,
    /// else the top nominally faster validated challenger (`nominal`) when
    /// still on `default_artifact` or after objective rescoring, else the
    /// current `incumbent`.
    fn best_for_expiry(
        &self,
        default_artifact: &str,
        is_validated: impl Fn(&Contender) -> bool,
    ) -> &Contender {
        self.resolved
            .iter()
            .map(|(_, configuration)| self.contender(configuration))
            .find(|contender| is_validated(contender))
            .or_else(|| {
                (self.incumbent().artifact == default_artifact || self.rescored)
                    .then(|| {
                        self.nominal
                            .iter()
                            .map(|(_, configuration)| self.contender(configuration))
                            .find(|contender| is_validated(contender))
                    })
                    .flatten()
            })
            .unwrap_or_else(|| {
                let incumbent = self.incumbent();
                if is_validated(incumbent) {
                    incumbent
                } else {
                    self.order
                        .iter()
                        .filter_map(|cfg| match &self.entries[cfg].outcome {
                            EntryOutcome::Contender(c) if c.artifact == default_artifact => Some(c),
                            _ => None,
                        })
                        .next()
                        .unwrap_or(incumbent)
                }
            })
    }

    fn kernel(&self, configuration: &Configuration) -> Option<&Arc<NativePrepared>> {
        self.kernels.get(configuration)
    }

    fn incumbent_kernel(&self) -> &Arc<NativePrepared> {
        self.kernels
            .get(&self.incumbent)
            .expect("the served choice holds its kernel")
    }

    fn measured_contenders(&self) -> impl Iterator<Item = (&Configuration, &Contender)> {
        self.entries
            .iter()
            .filter_map(|(configuration, entry)| match &entry.outcome {
                EntryOutcome::Contender(contender)
                    if matches!(contender.standing, ContenderStanding::Measured { .. }) =>
                {
                    Some((configuration, contender))
                }
                _ => None,
            })
    }

    /// What `contender`'s matched rounds beside the choice served now have
    /// shown: nothing, when its rounds were beside another.
    fn evidence(&self, contender: &Contender) -> Tally {
        match &contender.standing {
            ContenderStanding::Measured { against, evidence } if *against == self.incumbent => {
                *evidence
            }
            _ => Tally::default(),
        }
    }

    fn measured(
        &mut self,
        specialization: NativeSpecialization,
        formation: Option<FormationRecord>,
        kernel: Arc<NativePrepared>,
        points: Vec<PointMeasurement>,
        cost: Cost,
        evidence: Tally,
    ) {
        let artifact = kernel.artifact().0.clone();
        self.record(
            specialization,
            formation,
            artifact,
            Some(kernel),
            points,
            cost,
            evidence,
        );
    }

    /// Record a configuration measured and admitted at the timed points
    /// beside the served choice, where its rounds showed `evidence`, formed
    /// as `artifact`, and rank it against that choice.
    #[allow(clippy::too_many_arguments)]
    fn record(
        &mut self,
        specialization: NativeSpecialization,
        formation: Option<FormationRecord>,
        artifact: String,
        kernel: Option<Arc<NativePrepared>>,
        points: Vec<PointMeasurement>,
        cost: Cost,
        evidence: Tally,
    ) {
        let configuration = Configuration::of(&specialization);
        self.order.push(configuration.clone());
        let launches = kernel
            .as_deref()
            .map(NativePrepared::launch_programs)
            .unwrap_or_default();
        if let Some(kernel) = kernel {
            self.kernels.insert(configuration.clone(), kernel);
        }
        self.entries.insert(
            configuration.clone(),
            Entry {
                formation,
                outcome: EntryOutcome::Contender(Contender {
                    specialization,
                    artifact,
                    launches,
                    points,
                    confirmed: Vec::new(),
                    cost,
                    standing: ContenderStanding::Measured {
                        against: self.incumbent.clone(),
                        evidence,
                    },
                }),
            },
        );
        self.rank(&configuration);
    }

    /// Rank the measured challenger `configuration` against the served
    /// choice. Its lead is resolved when its rounds beside that choice say
    /// so, and nominal when its measured cost is below the choice's
    /// ([`Cost::improves_on`]). One whose rounds resolved a trail is not
    /// ranked again.
    fn rank(&mut self, configuration: &Configuration) {
        let incumbent = self.incumbent();
        let contender = self.contender(configuration);
        let verdict = self.evidence(contender).verdict(self.settings.error_rate);
        let gain = Gain(contender.cost.gain_over(&incumbent.cost));
        match verdict {
            Some(Verdict::Trails) => {
                self.contender_mut(configuration).standing = ContenderStanding::Trailing;
            }
            Some(Verdict::Leads) => {
                self.resolved.insert((gain, configuration.clone()));
            }
            None if contender.cost.improves_on(&incumbent.cost) => {
                self.nominal.insert((gain, configuration.clone()));
            }
            None => {}
        }
    }

    /// Rank every measured challenger again: what they are ranked against
    /// changed. The one place whose work follows the number measured.
    fn rerank(&mut self) {
        self.resolved.clear();
        self.nominal.clear();
        let measured = self
            .measured_contenders()
            .map(|(configuration, _)| configuration.clone())
            .collect::<Vec<_>>();
        for configuration in measured {
            self.rank(&configuration);
        }
    }

    /// Hold the settings leads are decided by.
    fn settings(&mut self, settings: &SearchSettings) {
        if self.settings != *settings {
            self.settings = settings.clone();
            self.rerank();
        }
    }

    /// `leader` holds `kernel`, formed again for its conversion.
    fn hold(&mut self, leader: &Configuration, kernel: Arc<NativePrepared>) {
        assert!(
            matches!(
                self.entries.get(leader).map(|entry| &entry.outcome),
                Some(EntryOutcome::Contender(_))
            ),
            "the leader is a contender"
        );
        self.kernels.insert(leader.clone(), kernel);
    }

    /// Reject a contender that could not be re-formed, sampled for
    /// conversion, or qualified at every coverage witness.
    fn reject(&mut self, configuration: &Configuration, exclusion: Exclusion) {
        self.kernels.remove(configuration);
        let entry = self
            .entries
            .get_mut(configuration)
            .expect("a rejected configuration is in the ledger");
        let EntryOutcome::Contender(contender) = &mut entry.outcome else {
            panic!("a rejected configuration is a contender");
        };
        let artifact = Some(std::mem::take(&mut contender.artifact));
        let launches = std::mem::take(&mut contender.launches);
        entry.outcome = EntryOutcome::Excluded {
            artifact,
            launches,
            exclusion,
        };
    }

    /// Rescore every contender's cost under `weighing` against `canonical`,
    /// resetting non-incumbent contenders (including previously served ones)
    /// to be ranked afresh against the current incumbent.
    fn rescore(&mut self, weighing: &Weighing, canonical: &[PointMeasurement]) {
        let incumbent = self.incumbent.clone();
        for (configuration, entry) in &mut self.entries {
            if let EntryOutcome::Contender(contender) = &mut entry.outcome {
                contender.cost = weighing.cost(&contender.points, canonical);
                if *configuration != incumbent {
                    contender.standing = ContenderStanding::Measured {
                        against: incumbent.clone(),
                        evidence: Tally::default(),
                    };
                }
            }
        }
        if self.order.len() > 1 {
            self.rescored = true;
            self.rerank();
        }
    }

    /// Promote `leader` to be the served choice.
    fn promote(&mut self, leader: Configuration) {
        self.contender_mut(&leader).standing = ContenderStanding::Served;
        self.served.push(leader.clone());
        self.incumbent = leader;
        self.rescored = false;
    }

    /// Release the kernel of every configuration that neither serves nor
    /// leads: the served incumbent's and the leader's owed a conversion,
    /// resolved or nominal, are the only kernels a unit holds between
    /// pieces of work.
    fn release(&mut self) {
        let Self {
            incumbent,
            resolved,
            nominal,
            kernels,
            ..
        } = self;
        let leaders = [
            Some(&*incumbent),
            resolved.first().map(|(_, leader)| leader),
            nominal.first().map(|(_, leader)| leader),
        ];
        kernels.retain(|configuration, _| {
            leaders
                .iter()
                .flatten()
                .any(|leader| *leader == configuration)
        });
    }

    /// Record that `configuration`, formed as `kernel` if it was formed,
    /// could not be measured or admitted.
    fn exclude(
        &mut self,
        configuration: Configuration,
        formation: Option<FormationRecord>,
        kernel: Option<&NativePrepared>,
        exclusion: Exclusion,
    ) {
        self.order.push(configuration.clone());
        self.entries.insert(
            configuration,
            Entry {
                formation,
                outcome: EntryOutcome::Excluded {
                    artifact: kernel.map(|kernel| kernel.artifact().0.clone()),
                    launches: Vec::new(),
                    exclusion,
                },
            },
        );
    }

    /// The leader owed its conversion, if any: the measured challenger
    /// whose resolved lead gains most on the served choice.
    fn leader(&self) -> Option<&Configuration> {
        self.resolved.first().map(|(_, leader)| leader)
    }

    /// The measured challenger whose nominal lead gains most on the served
    /// choice, and that gain: its measured cost is below the served
    /// choice's, and its rounds beside that choice have resolved nothing
    /// yet.
    fn nominal(&self) -> Option<(&Configuration, f64)> {
        self.nominal
            .first()
            .map(|(gain, leader)| (leader, gain.0))
    }

    /// One record per configuration reached. A measurement is recorded
    /// when it is taken, whether or not its configuration ever serves, and
    /// every observation `validator` holds of a configuration's artifact is
    /// its record's, whatever its verdict; the defaults are the reference
    /// and carry no evidence against themselves.
    fn records(&self, validator: &Validator) -> Vec<ConfigurationRecord> {
        self.order
            .iter()
            .map(|configuration| {
                let entry = &self.entries[configuration];
                let (launches, artifact, outcome) = match &entry.outcome {
                    EntryOutcome::Contender(contender) => (
                        contender.launches.clone(),
                        Some(contender.artifact.clone()),
                        Outcome::Measured {
                            points: contender.points.clone(),
                            confirmed: contender.confirmed.clone(),
                        },
                    ),
                    EntryOutcome::Excluded {
                        artifact,
                        launches,
                        exclusion,
                    } => (
                        launches.clone(),
                        artifact.clone(),
                        Outcome::Excluded(exclusion.clone()),
                    ),
                };
                ConfigurationRecord {
                    formation: entry.formation,
                    launches,
                    configuration: configuration.clone(),
                    observations: artifact
                        .as_deref()
                        .map(|artifact| validator.held(artifact))
                        .unwrap_or_default(),
                    artifact,
                    outcome,
                }
            })
            .collect()
    }
}

/// Candidate eligibility covers the entire served numerical scope, independently
/// of objective weights. Untimed witnesses are constructed and released one at
/// a time; what is observed at them is the validator's, as at timed points.
struct ScopeQualification<'s, 'a> {
    deadline: Deadline,
    source: &'s mut dyn PointSource<'a>,
    points: &'s mut [PointState],
    indices: &'s [usize],
    validator: &'s Validator,
    /// The artifacts admitted at every untimed witness.
    covered: &'s mut BTreeSet<String>,
    default: &'s str,
    /// The key of the checked configuration at a point where the given
    /// launches work.
    key: &'s dyn Fn(Vec<usize>) -> LaunchKey,
    building_seconds: f64,
    validating_seconds: f64,
    reference_seconds: f64,
}

impl ScopeQualification<'_, '_> {
    /// Check `kernel` at every untimed point. The check runs to its end or
    /// to its first failing witness: eligibility is published only after
    /// every witness admits, while what was observed before a failure
    /// stays recorded without making its artifact eligible.
    fn qualify(&mut self, kernel: &Arc<NativePrepared>) -> Result<(), WorkError<Exclusion>> {
        let artifact = &kernel.artifact().0;
        // No check is owed for the reference or an empty witness set.
        if artifact == self.default || self.indices.is_empty() {
            self.covered.insert(artifact.clone());
            return Ok(());
        }
        for &index in self.indices {
            self.deadline.check(Duration::ZERO)?;
            let began = Instant::now();
            let built = self.source.build(index);
            self.building_seconds += began.elapsed().as_secs_f64();
            let result = (|| {
                let inputs = built.map_err(Exclusion::from)?;
                let mut point = TuningPoint::new(&self.points[index].spec, inputs)
                    .and_then(|point| self.validator.point(point))
                    .map_err(|error| Exclusion::Execution(error.to_string()))?;
                let validating = Instant::now();
                let references_before = self.validator.reference_seconds();
                let admitted = point.admit_before(None, kernel, self.key, self.deadline);
                self.validating_seconds += validating.elapsed().as_secs_f64();
                self.reference_seconds +=
                    (self.validator.reference_seconds() - references_before).max(0.0);
                // The witness is held for this check alone.
                point.release();
                admitted
            })();
            self.source.release(index);
            self.points[index].check.observe(began.elapsed().as_secs_f64());
            result?;
        }
        self.covered.insert(artifact.clone());
        Ok(())
    }
}

/// Tune one unit within its budget: its canonical defaults formed, then the
/// [`UnitSearch`]'s work started piece by piece while each piece's whole
/// price fits what remains ([`Quote::fits`]), under the original cutoff;
/// or a survey of the work of every admissible configuration that runs work
/// of its own at the points ([`SurveyDomain`]). The result is the unit's
/// served choice when no further piece fits.
pub fn tune(request: TuneRequest<'_, '_>) -> Result<TuningResult, TuneError> {
    let began = Instant::now();
    let TuneRequest {
        charges,
        module,
        entry,
        bindings,
        statics,
        cpu,
        points,
        validation,
        strategy,
    } = request;
    let device = charges.device();
    // The standalone consumer owns its formation's threads as a load's
    // tuner owns the load's: a device nobody lent workers gets its own for
    // this tuning, and they leave with it.
    struct Staffed<'d>(&'d DeviceInner);
    impl Drop for Staffed<'_> {
        fn drop(&mut self) {
            self.0.staff(None);
        }
    }
    let _staffed = device.programs.workers().is_none().then(|| {
        device.staff(Some(device.formation_workers()));
        Staffed(device)
    });
    let request = UnitRequest {
        charges,
        module,
        entry,
        bindings,
        statics,
        cpu,
        validation,
    };
    match strategy {
        Strategy::Search(plan) => {
            let mut unit = UnitSearch::open(request)?;
            unit.prepare_defaults(points)?;
            unit.plan(UnitPlan {
                settings: plan.settings,
                min_sample_seconds: plan.min_sample_seconds,
                start: plan.start,
            });
            // The standalone consumer admits work by the same rule as the
            // multi-unit allocator.
            while let Some(work) = unit.next() {
                let remaining = plan.allowance.saturating_sub(began.elapsed());
                if !work.quote.fits(remaining, unit.longest_operation()) {
                    break;
                }
                unit.perform(points, Some(began + plan.allowance))?;
            }
            unit.terminal()
        }
        Strategy::Survey(plan) => {
            UnitSearch::open_over(request, &plan.domains)?.survey(points, plan)
        }
    }
}

/// What opening a unit's search needs.
pub struct UnitRequest<'r> {
    /// What the tuning allocates through: its device's charges.
    pub charges: &'r Charges,
    pub module: Arc<CheckedModule>,
    pub entry: EntryId,
    pub bindings: ElementBindings,
    /// Values of every static dimension.
    pub statics: NativeSpecialization,
    pub cpu: Option<&'static CpuNativeKernels>,
    /// What every candidate is held to against the native default.
    pub validation: NumericalRequirement,
}

/// The defaults formed, the numerical validation reference (identical to
/// `kernel` unless an `arithmetic` parameter declares a distinct `reference`
/// whose work differs on this unit's served shapes, in which case it is
/// prepared lazily on first discovery), and the validator of every point
/// against that reference.
struct Ground {
    kernel: Arc<NativePrepared>,
    reference: Option<Arc<NativePrepared>>,
    validator: Validator,
}

impl Ground {
    /// The artifact whose output the unit treats as its ground truth:
    /// the distinct reference kernel when one was prepared, otherwise the
    /// grounded canonical kernel.
    fn reference_artifact(&self) -> &str {
        &self.reference.as_ref().unwrap_or(&self.kernel).artifact().0
    }
}

/// Whether `default` and `reference` activate the exact same launches with
/// the exact same read parameter values on every served shape of the unit.
fn same_work_on_served(
    implementation: &NativeImplementation,
    default: &NativeSpecialization,
    reference: &NativeSpecialization,
    served: &[BTreeMap<String, u64>],
) -> bool {
    if default == reference {
        return true;
    }
    if served.is_empty() {
        return false;
    }
    let keying = Keying::of(implementation);
    served.iter().all(|shape| {
        let active = |spec: &NativeSpecialization| -> Option<Vec<usize>> {
            let mut launches = Vec::new();
            for (ordinal, launch) in implementation.launches.iter().enumerate() {
                let holds = match &launch.when {
                    None => true,
                    Some(condition) => condition
                        .holds(
                            &|name| shape.get(name).copied().or_else(|| spec.static_value(name)),
                            &|name| spec.launch_param(ordinal, name).or_else(|| spec.param(name)),
                        )
                        .ok()?,
                };
                if holds {
                    launches.push(ordinal);
                }
            }
            Some(launches)
        };
        let (Some(def_launches), Some(ref_launches)) = (active(default), active(reference)) else {
            return false;
        };
        if def_launches != ref_launches {
            return false;
        }
        keying.key(implementation, def_launches, default)
            == keying.key(implementation, ref_launches, reference)
    })
}

/// A point discovered: built, and the defaults measured there.
struct Timed<'a> {
    point: PreparedPoint<'a>,
    defaults: PointMeasurement,
    /// The dimensions of the point's calls, read when its inputs were
    /// first built: planning the search needs them, not the inputs.
    shape: PointShape,
}

/// Per-point specification and observed operation classes for a unit.
struct PointState {
    spec: PointSpec,
    /// Building this point's inputs: its class.
    build: Observed,
    /// The whole check of this untimed point: its class.
    check: Observed,
    /// What making this point's inputs resident added to the bytes held:
    /// its class, observed when the point is discovered and whenever its
    /// inputs are built again.
    resident_bytes: Observed,
}

impl PointState {
    fn new(spec: PointSpec) -> Self {
        Self {
            spec,
            build: Observed::default(),
            check: Observed::default(),
            resident_bytes: Observed::default(),
        }
    }
}

/// Cached result of [`UnitSearch::next`], together with the formation
/// classes its compile quote read so external cache changes invalidate it.
enum OfferCache {
    Stale,
    Cached {
        work: Option<Work>,
        forming: Vec<(Formable, Formative)>,
    },
}

/// Which leader a conversion piece acts on.
#[derive(Clone, Copy)]
enum Conversion {
    Promote,
    Confirm,
}

/// How far a unit's tuning has progressed.
enum Progress<'a> {
    /// Opened, before canonical defaults are formed and handed to serving.
    Ungrounded {
        plan: Option<UnitPlan>,
    },
    /// Canonical defaults are formed and served; optional work advances
    /// through discovery and then search.
    Grounded {
        ground: Ground,
        /// Whether a deadline cut off optional work; no further work is
        /// offered, while the served choice and completed evidence remain
        /// readable ([`UnitSearch::terminal`], [`UnitSearch::release`]).
        expired: bool,
        phase: SearchPhase<'a>,
    },
}

/// How far a grounded unit's optional work is.
enum SearchPhase<'a> {
    /// Measuring the defaults: the surveyor, optional search plan, and each
    /// point's slot by its position among the unit's points.
    Discovering {
        plan: Option<UnitPlan>,
        surveyor: PointSurveyor,
        slots: Vec<Option<Timed<'a>>>,
    },
    Searching(Box<Searching<'a>>),
}

/// A unit searching at its timed points.
struct Searching<'a> {
    /// How the unit's search measures and searches.
    plan: UnitPlan,
    /// The timed points. Each keeps what was learned at it; its inputs are
    /// resident only while the unit's work uses them
    /// ([`UnitSearch::release`]).
    points: Vec<PreparedPoint<'a>>,
    /// Each timed point's position among the unit's points.
    timed: Vec<usize>,
    /// The points not timed: a leader is checked there before it serves.
    untimed: Vec<usize>,
    /// The artifacts admitted at every untimed point.
    covered: BTreeSet<String>,
    /// The defaults' measurement at the timed points: the reference of
    /// every cost.
    canonical: Vec<PointMeasurement>,
    ledger: Ledger,
    run: Run,
    /// The next challenger work, planned when the last ended.
    planned: Option<Piece>,
    /// What admitting one challenger at the timed points has taken, in
    /// either order of its tests: the classes every challenger's admission
    /// is priced by.
    admission: Admission,
    /// How the rounds of the unit's comparisons have come out: what the
    /// rounds of its next session are priced by.
    rates: Rates,
    /// What planning the next piece has taken, each planning with the
    /// requests it made of the declared domain
    /// ([`GroupSearch::requests`]): a domain that admits few of the
    /// assignments it declares is asked for many to find the next
    /// challengers, inside the budget.
    planning: Linear,
}

/// The challengers one [`Stage::Form`] or [`Stage::Measure`] forms and
/// measures.
#[derive(Clone, Debug)]
pub enum Piece {
    /// Whole configurations, each measured as itself: every other form's
    /// representative, or every boundary base still unmeasured, or every
    /// coverage candidate, or every generated combination. They are formed
    /// together: one compile per launch source, or their programs at once.
    Whole(Vec<NativeSpecialization>),
    /// Candidates of one group measured together against the group's
    /// `baseline`, with the candidates measured next (`ahead`) formed in
    /// the same compile where one compile of a launch's source forms them.
    Sweep {
        group: usize,
        baseline: Vec<PointMeasurement>,
        ready: Vec<NativeSpecialization>,
        ahead: Vec<NativeSpecialization>,
    },
}

impl Piece {
    /// The challengers the piece measures.
    pub fn challengers(&self) -> &[NativeSpecialization] {
        match self {
            Piece::Whole(specializations) => specializations,
            Piece::Sweep { ready, .. } => ready,
        }
    }

    /// The challengers measured after the piece's whose launch variants
    /// its compile also forms.
    fn ahead(&self) -> &[NativeSpecialization] {
        match self {
            Piece::Whole(_) => &[],
            Piece::Sweep { ahead, .. } => ahead,
        }
    }

    /// Measure only the first challenger: a whole piece's others are
    /// planned again, a sweep's follow it.
    fn keep_first(&mut self) {
        match self {
            Piece::Whole(challengers) => challengers.truncate(1),
            Piece::Sweep { ready, ahead, .. } => {
                let rest = ready.split_off(ready.len().min(1));
                ahead.splice(0..0, rest);
            }
        }
    }
}

/// A unit's search as it runs on the device: the order it asks its domain
/// in, and what forming and measuring what it asks for holds.
struct Run {
    search: GroupSearch,
    keying: Keying,
    /// Every configuration placed in this run writes its results here.
    outputs: OutputPool,
    /// Measurements by point and key, in the unit's canonical units: a
    /// point with the same active launches and parameters runs the same
    /// work under every candidate and boundary.
    samples: BTreeMap<(usize, LaunchKey), PointMeasurement>,
    /// The order of every round's samples, from session to session.
    shuffle: Shuffle,
    /// The device's sustained clock, shared across the load's units on the
    /// same device ([`Clock`]).
    clock: ClockSlot,
    /// The order the unit's challengers take their two tests in.
    sequence: Sequence,
}

/// One unit's tuning, advanced one piece of work at a time so that a
/// consumer tuning several units decides which of them the next piece
/// belongs to.
///
/// From [`UnitSearch::prepare_defaults`] on, the unit holds a legal served
/// choice and a complete record of it ([`UnitSearch::terminal`]): first its
/// canonical defaults. Everything after is optional and can only replace
/// that choice with a better one, atomically; nothing is owed at the end.
/// [`UnitSearch::next`] names the next piece with its whole price, and
/// [`UnitSearch::perform`] runs it to its end:
///
/// - [`Stage::Discovery`]: one point's inputs built and the defaults
///   measured there, until every discovery point has both;
/// - [`Stage::Form`]: the first representative of each other structural
///   form, formed, measured and admitted like any challenger, ahead of
///   every refinement, whichever way the unit's programs are formed;
/// - [`Stage::Measure`]: a challenger formed, admitted at the timed points
///   and measured there in rounds matched with the served choice, and
///   recorded whatever it measures;
/// - [`Stage::Promote`]: the leader among the challengers whose rounds
///   resolved a lead over the served choice, checked at the untimed points
///   and on success served in its place. A resolved lead is converted
///   before any further challenger is measured;
/// - [`Stage::Confirm`]: more matched rounds for the leader among those
///   whose lead is nominal, and its conversion if they resolve it.
pub struct UnitSearch<'a> {
    charges: Charges,
    module: Arc<CheckedModule>,
    entry: EntryId,
    bindings: ElementBindings,
    statics: NativeSpecialization,
    cpu: Option<&'static CpuNativeKernels>,
    backend: seismic_lang::registry::BackendName,
    implementation: OnDevice,
    logical: Arc<LogicalEntry>,
    mutable: Vec<(usize, String)>,
    default: NativeSpecialization,
    reference: NativeSpecialization,
    /// True once `discover_point` fell back from a distinct hardware-optimal
    /// default to `reference` after `Exclusion::Validation`.
    fell_back_to_reference: bool,
    unit: Unit,
    /// The unit's points and their per-point observed classes, once a step
    /// was given their source.
    points: Vec<PointState>,
    /// The served shapes beyond the points', learned with them.
    served: Vec<BTreeMap<String, u64>>,
    /// The programs the unit has formed, the canonical program's among
    /// them from when it is formed: their one owner, whoever forms them.
    programs: Programs,
    /// The device's sustained clock, shared by all tuning units on the same
    /// device so it is established once per load instead of once per unit.
    clock: ClockSlot,
    progress: Progress<'a>,
    /// Measuring the defaults at one discovery point: its class.
    discovering: Observed,
    /// The longest planning of the search: an operation of no repeated
    /// class.
    longest: f64,
    /// What measuring one challenger added at its most to the bytes held
    /// with the unit's inputs resident, and what one conversion did: the
    /// classes a challenger piece's and a conversion's bytes are priced by.
    measure_bytes: Observed,
    conversion_bytes: Observed,
    /// The most a single piece of the unit's operations added to the bytes
    /// held beyond the inputs the piece kept resident: what an unpriced
    /// footprint is held to ([`Footprint::fits`]). A piece's inputs stay
    /// resident and are counted in what is held from then on, so holding an
    /// operation to their build again counted them twice: a unit's first
    /// challengers were held to the 19.25 GB its discovery built, as a
    /// 21.66 GB piece. None until a piece of the unit has been measured:
    /// an unpriced footprint then has no bound, and its piece runs with no
    /// other such piece in flight, on the room as it is. A measure of 0
    /// bytes is a price like any other.
    largest_bytes: Option<u64>,
    /// What compiles of this unit took: the price of every compile of it.
    formation_price: Mutex<FormationPrice>,
    time: TuningTime,
    /// What forming inside pieces past their compiles, replanning after
    /// them and releasing their kernels took ([`Spent::forming`],
    /// [`Spent::replanning`], [`Spent::releasing`]).
    forming: f64,
    replanning: f64,
    releasing: f64,
    /// The next piece of work as last derived ([`UnitSearch::next`]); stale
    /// since the unit's state last changed. With it, what each formation
    /// its price read does as it was read then.
    offer: std::cell::RefCell<OfferCache>,
}

impl<'a> UnitSearch<'a> {
    pub fn open(request: UnitRequest<'_>) -> Result<Self, TuneError> {
        Self::open_over(request, &BTreeMap::new())
    }

    /// Open the unit with `domains` replacing the declared value lists of
    /// the parameters they name (a survey's widened space).
    fn open_over(
        request: UnitRequest<'_>,
        domains: &BTreeMap<String, Vec<u64>>,
    ) -> Result<Self, TuneError> {
        let UnitRequest {
            charges,
            module,
            entry,
            bindings,
            statics,
            cpu,
            validation: requirement,
        } = request;
        let device = charges.device();
        let backend = super::backend_name(&device.kind);
        let entry_name = super::entry_name(&module, entry);
        let offered = super::offered_cached(device, &module, entry, &bindings).ok_or_else(|| {
            TuneError::Declaration(format!(
                "`{entry_name}` has no native implementation for `{}`",
                backend.as_str()
            ))
        })?;
        let implementation = (*offered)
            .clone()
            .with_defaults_at(&statics)
            .map_err(|error| TuneError::Declaration(error.to_string()))?
            .adjusted(|implementation| {
                fix(implementation, statics.params())?;
                widen(implementation, domains)
            })?;
        // Every configuration formed is this one entry at these bindings.
        let logical = Arc::clone(
            &super::cached_logical_entry(device, &module, entry, &bindings)
                .map_err(|error| TuneError::Declaration(error.to_string()))?
                .logical,
        );
        let mutable = mutable_parameters(&logical);
        let implementation_identity =
            implementation_digest(device, &module, entry, &bindings, &statics, cpu)?;
        let default = implementation
            .default_specialization(&statics)
            .map_err(|error| TuneError::Declaration(error.to_string()))?;
        let reference = implementation
            .reference_specialization(&statics)
            .map_err(|error| TuneError::Declaration(error.to_string()))?;
        let launch_scoped = implementation.launch_scoped();
        let clock = shared_clock(device);
        Ok(Self {
            unit: Unit {
                tuning_identity: device.tuning_identity(),
                entry: entry_name,
                backend: backend.as_str().to_owned(),
                requirement,
                implementation_identity,
                parameters: entry_parameters(&implementation),
            },
            charges: charges.clone(),
            module,
            entry,
            bindings,
            statics,
            cpu,
            backend,
            clock,
            implementation,
            logical,
            mutable,
            default,
            reference,
            fell_back_to_reference: false,
            points: Vec::new(),
            served: Vec::new(),
            programs: Programs::of(launch_scoped),
            progress: Progress::Ungrounded { plan: None },
            discovering: Observed::default(),
            longest: 0.,
            measure_bytes: Observed::default(),
            conversion_bytes: Observed::default(),
            largest_bytes: None,
            formation_price: Mutex::new(FormationPrice::default()),
            time: TuningTime::default(),
            forming: 0.,
            replanning: 0.,
            releasing: 0.,
            offer: std::cell::RefCell::new(OfferCache::Stale),
        })
    }

    fn invalidate_offer(&mut self) {
        *self.offer.get_mut() = OfferCache::Stale;
    }

    fn ground(&self) -> Option<&Ground> {
        match &self.progress {
            Progress::Ungrounded { .. } => None,
            Progress::Grounded { ground, .. } => Some(ground),
        }
    }

    fn searching(&self) -> Option<&Searching<'a>> {
        match &self.progress {
            Progress::Grounded {
                phase: SearchPhase::Searching(searching),
                ..
            } => Some(searching),
            _ => None,
        }
    }

    fn is_expired(&self) -> bool {
        matches!(self.progress, Progress::Grounded { expired: true, .. })
    }

    /// Learn the unit's points from `source`, at the first step given one.
    fn describe(&mut self, source: &dyn PointSource<'a>) -> Result<(), TuneError> {
        if self.points.is_empty() {
            let specs = source.points();
            if specs.is_empty() {
                return Err(TuneError::NoPoints);
            }
            self.served = source.served();
            self.points = specs.into_iter().map(PointState::new).collect();
            self.invalidate_offer();
        }
        Ok(())
    }

    /// The mandatory work of a unit: form the declared canonical program
    /// and hand it to serving. From here the unit holds a legal served
    /// choice ([`UnitSearch::terminal`]); a failure here is the unit's only
    /// preparation failure. Formation alone creates no evidence.
    pub fn prepare_defaults(&mut self, source: &mut dyn PointSource<'a>) -> Result<(), TuneError> {
        match self.grounding(source)? {
            Some(grounding) => self.grounded(grounding.run()),
            None => Ok(()),
        }
    }

    /// The compile of the unit's mandatory work, to run on any thread;
    /// none once the canonical program is formed. Units' canonical
    /// programs form concurrently; each unit then takes its own
    /// ([`UnitSearch::grounded`]).
    pub fn grounding(
        &mut self,
        source: &dyn PointSource<'a>,
    ) -> Result<Option<Grounding>, TuneError> {
        self.describe(source)?;
        let distinct_reference = !same_work_on_served(
            self.implementation.implementation(),
            &self.default,
            &self.reference,
            &self.served,
        );
        Ok(matches!(self.progress, Progress::Ungrounded { .. }).then(|| Grounding {
            charges: self.charges.clone(),
            module: Arc::clone(&self.module),
            entry: self.entry,
            logical: self.logical.clone(),
            bindings: self.bindings.clone(),
            default: self.default.clone(),
            reference: distinct_reference.then(|| self.reference.clone()),
            cpu: self.cpu,
            implementation: self.implementation.implementation().clone(),
            served: self.served.clone(),
        }))
    }

    /// Take the canonical program formed for this unit and hand it to
    /// serving: the end of the unit's mandatory work.
    pub fn grounded(&mut self, grounded: Grounded) -> Result<(), TuneError> {
        let kernel = grounded.kernel?;
        let identical_reference = same_work_on_served(
            self.implementation.implementation(),
            &self.default,
            &self.reference,
            &self.served,
        );
        let validator = Validator::new(
            &self.logical,
            &self.mutable,
            &self.unit.requirement,
            &kernel,
            &self.charges,
        );
        let reference = if identical_reference {
            Some(kernel.clone())
        } else if let Some((ref_kernel, ref_elapsed)) = grounded.reference {
            self.time.forming_seconds += ref_elapsed.as_secs_f64();
            validator.set_reference(&ref_kernel);
            Some(ref_kernel)
        } else {
            None
        };
        kernel
            .hand_off()
            .map_err(|error| TuneError::Handoff(error.to_string()))?;
        self.programs.grounded(&self.implementation, &self.default, &kernel);
        self.time.forming_seconds += grounded.elapsed.as_secs_f64();
        // Every launch of the canonical program, or the one program.
        self.formation_price
            .get_mut()
            .expect("formation price lock")
            .canonical = grounded.elapsed;
        let plan = match &mut self.progress {
            Progress::Ungrounded { plan } => plan.take(),
            Progress::Grounded { .. } => panic!("canonical defaults were already prepared"),
        };
        let surveyor = PointSurveyor::with_clock(
            &self.implementation,
            true,
            &self.charges,
            self.clock.clone(),
        );
        let slots = self.points.iter().map(|_| None).collect();
        self.progress = Progress::Grounded {
            ground: Ground {
                reference,
                kernel,
                validator,
            },
            expired: false,
            phase: SearchPhase::Discovering {
                plan,
                surveyor,
                slots,
            },
        };
        self.invalidate_offer();
        Ok(())
    }

    /// What `piece` compiles before it measures, and so what may be
    /// compiled ahead of it: the launch sources its challengers run that no
    /// held program has, or the programs of its challengers not yet
    /// formed. A formation that renders no program (every CPU
    /// implementation: its kernels are compiled into the binary) compiles
    /// nothing: the piece prepares it as it starts, for nothing a compile
    /// is priced by. Quoted as a compile, its first call was an operation
    /// of a class not yet observed, priced at the load's longest operation
    /// (6 s on an EPYC 9V45 tuning gemma-4-e2b), and every unit's first
    /// piece waited behind that forecast while a unit whose formation had
    /// been observed took the device for the rest of the minute.
    fn compiled_ahead(&self, piece: &Piece) -> Vec<Formable> {
        let formation = self.formation();
        self.programs
            .formables(&self.implementation, piece.challengers(), piece.ahead())
            .into_iter()
            .filter(|formable| formation.compiles(formable))
            .collect()
    }

    /// The compile of the unit's next piece of work
    /// ([`Work::forming`]), to run ahead of it on any thread while the
    /// device does other work; none when the piece compiles nothing ahead.
    /// The piece then forms nothing ([`UnitSearch::formed`]).
    pub fn forming(&self) -> Option<Forming> {
        let searching = self.searching()?;
        if !matches!(self.next()?.stage, Stage::Form | Stage::Measure) {
            return None;
        }
        self.formation()
            .forming(self.compiled_ahead(searching.planned.as_ref()?))
    }

    /// Hold the programs of the next piece's compile, which ran
    /// ([`UnitSearch::forming`]). Returns what the compile took.
    pub fn formed(&mut self, formed: Formed) -> Result<Duration, TuneError> {
        assert!(
            self.searching().is_some(),
            "only a search's piece compiles ahead"
        );
        let elapsed = self.programs.hold(
            formed,
            self.formation_price
                .get_mut()
                .expect("formation price lock"),
        )?;
        self.time.forming_seconds += elapsed.as_secs_f64();
        self.invalidate_offer();
        Ok(elapsed)
    }

    /// How the unit's optional work measures and searches.
    pub fn plan(&mut self, plan: UnitPlan) {
        match &mut self.progress {
            Progress::Ungrounded { plan: slot }
            | Progress::Grounded {
                phase: SearchPhase::Discovering { plan: slot, .. },
                ..
            } => {
                // The same plan again changes nothing the unit offers.
                if slot.as_ref() == Some(&plan) {
                    return;
                }
                *slot = Some(plan);
            }
            Progress::Grounded {
                phase: SearchPhase::Searching(searching),
                ..
            } => {
                if searching.plan == plan {
                    return;
                }
                searching.ledger.settings(&plan.settings);
                searching.plan = plan;
            }
        }
        self.invalidate_offer();
    }

    fn formation(&self) -> Formation<'_> {
        Formation {
            charges: &self.charges,
            module: &self.module,
            entry: self.entry,
            logical: &self.logical,
            bindings: &self.bindings,
            cpu: self.cpu,
            implementation: &self.implementation,
            default: &self.default,
            served: &self.served,
            price: &self.formation_price,
        }
    }

    /// The timed points built so far.
    fn prepared_points(&self) -> Box<dyn Iterator<Item = &PreparedPoint<'a>> + '_> {
        match &self.progress {
            Progress::Ungrounded { .. } => Box::new(std::iter::empty()),
            Progress::Grounded {
                phase: SearchPhase::Discovering { slots, .. },
                ..
            } => Box::new(slots.iter().flatten().map(|timed| &timed.point)),
            Progress::Grounded {
                phase: SearchPhase::Searching(searching),
                ..
            } => Box::new(searching.points.iter()),
        }
    }

    /// What the device's clock did since this was last asked: its raises and
    /// its establishment ([`Clock::raises`]).
    fn raises(&self) -> Vec<Raise> {
        self.clock
            .borrow()
            .as_ref()
            .map_or_else(Vec::new, |clock| clock.raises())
    }

    /// Everything the unit's operations have taken so far, by class.
    fn spent(&self) -> Spent {
        let mut spent = Spent {
            compiling: self
                .formation_price
                .lock()
                .expect("formation price lock")
                .total(),
            building: self.points.iter().map(|point| point.build.total()).sum(),
            checking: self.points.iter().map(|point| point.check.total()).sum(),
            forming: self.forming,
            replanning: self.replanning,
            releasing: self.releasing,
            ..Spent::default()
        };
        for point in self.prepared_points() {
            let prices = point.prices();
            spent.placing += prices.placement.total();
            spent.witnessing += prices.witness.total();
            spent.warming += prices.warm.total();
            spent.sampling += prices.sample.total();
        }
        if let Some(searching) = self.searching() {
            spent.planning = searching.planning.total();
        }
        spent
    }

    /// Give up what only running work needs. A unit's inputs are owned by
    /// its work: every point's built inputs, the default's observations of
    /// them and the result storage of its placements leave with this call,
    /// and the source drops what it built ([`PointSource::release`]). The
    /// unit keeps its served choice, the kernels of that choice and of a
    /// leader, its record and the prices of its operation classes: numbers,
    /// identities and what serving takes. Work that follows builds the
    /// inputs again, and is priced with that ([`UnitSearch::next`]). A unit
    /// with no work left gives up its held programs too.
    ///
    /// Whether a unit's inputs stay between two pieces of its work is its
    /// consumer's decision: building them again costs seconds of the
    /// load's budget and holding them costs bytes of the device's plan,
    /// and only the consumer sees both across units.
    pub fn release(&mut self, source: &mut dyn PointSource<'a>) {
        let exhausted = self.next().is_none();
        // A piece that follows builds the inputs again.
        self.invalidate_offer();
        match &mut self.progress {
            Progress::Ungrounded { .. } => {}
            Progress::Grounded {
                phase: SearchPhase::Discovering { surveyor, slots, .. },
                ..
            } => {
                surveyor.outputs.release();
                for (index, timed) in slots.iter_mut().enumerate() {
                    if let Some(timed) = timed.as_mut().filter(|timed| timed.point.resident()) {
                        timed.point.release();
                        source.release(index);
                    }
                }
            }
            Progress::Grounded {
                phase: SearchPhase::Searching(searching),
                ..
            } => {
                for (point, index) in searching.points.iter_mut().zip(&searching.timed) {
                    if point.resident() {
                        point.release();
                        source.release(*index);
                    }
                }
                searching.run.outputs.release();
                if exhausted {
                    self.programs.clear();
                }
            }
        }
    }

    /// Offer the next piece with one challenger fewer ([`UnitSearch::next`]
    /// then prices the smaller piece); false when it has one challenger or
    /// measures none. The challenger left out is measured next: nothing
    /// asked of the domain is lost. A consumer asks this when the piece's
    /// seconds do not fit what remains, so that the last piece of a budget
    /// is the largest that fits it.
    pub fn narrow(&mut self) -> bool {
        let Progress::Grounded {
            phase: SearchPhase::Searching(searching),
            ..
        } = &mut self.progress
        else {
            return false;
        };
        let narrowed = match &mut searching.planned {
            Some(Piece::Whole(challengers)) if challengers.len() > 1 => {
                challengers.pop();
                true
            }
            Some(Piece::Sweep { ready, ahead, .. }) if ready.len() > 1 => {
                let next = ready.pop().expect("more than one challenger");
                ahead.insert(0, next);
                true
            }
            _ => false,
        };
        if narrowed {
            self.invalidate_offer();
        }
        narrowed
    }

    /// Whether any of the unit's points has its inputs resident.
    pub fn holds_inputs(&self) -> bool {
        self.prepared_points().any(|point| point.resident())
    }

    /// The allocations the unit's resident inputs bind, each once: its
    /// identity and its backed bytes. None when the unit holds no inputs.
    /// An allocation other units' inputs bind too is among them: what
    /// giving it up returns is for whoever holds every binding to say.
    pub fn bound_allocations(&self) -> Option<Vec<(u64, u64)>> {
        self.holds_inputs().then(|| {
            self.prepared_points()
                .filter(|point| point.resident())
                .flat_map(PreparedPoint::tensors)
                .map(|tensor| tensor.allocation_bytes())
                .collect::<BTreeMap<_, _>>()
                .into_iter()
                .collect()
        })
    }

    /// The price in bytes of one held program of the unit: the mean of
    /// what its compiles added for each program they formed, nothing when
    /// that mean is below nothing; none before a compile of the unit ran.
    fn program_price(&self) -> Option<f64> {
        self.formation_price
            .lock()
            .expect("formation price lock")
            .program_bytes
            .price()
            .map(|bytes| bytes.max(0.))
    }

    /// How many programs the unit's search holds formed: what it gives up
    /// when its consumer asks ([`UnitSearch::give_up_programs`]). The
    /// programs of the served choice and of a leader are their kernels',
    /// not among these.
    pub fn programs_held(&self) -> usize {
        if self.searching().is_some() {
            self.programs.holding()
        } else {
            0
        }
    }

    /// What the unit's held programs hold, as forming them was observed to
    /// add: what giving them up is taken to give back.
    pub fn held_programs(&self) -> u64 {
        self.program_price().map_or(0, |price| {
            (price * self.programs_held() as f64).ceil() as u64
        })
    }

    /// Give up the programs the unit's search holds. A piece that follows
    /// forms what it runs again and is priced with that, in seconds and in
    /// bytes. Whether a unit's programs stay between two pieces of its work
    /// is its consumer's decision, as with its inputs
    /// ([`UnitSearch::release`]): forming them again costs seconds of the
    /// load's budget and holding them costs bytes, and only the consumer
    /// sees both across units.
    pub fn give_up_programs(&mut self) {
        self.programs.clear();
        self.invalidate_offer();
    }

    /// The bytes held now ([`held_bytes`]).
    fn held(&self) -> u64 {
        held_with(&self.charges, self.ground())
    }

    /// The most a single piece of this unit's operations has added to the
    /// bytes held beyond the inputs it kept resident: what
    /// [`Footprint::fits`] holds an unpriced operation to; none until a
    /// piece of it has been measured.
    pub fn largest_footprint(&self) -> Option<u64> {
        self.largest_bytes
    }

    /// What making resident the timed points that are not costs the next
    /// piece: each one's building, in seconds and in bytes.
    fn rebuild(&self, searching: &Searching<'a>) -> (Quote, Footprint) {
        let (mut quote, mut footprint) = (Quote::default(), Footprint::default());
        for (point, index) in searching.points.iter().zip(&searching.timed) {
            if !point.resident() {
                let state = &self.points[*index];
                quote.add(state.build.price(), 1);
                footprint.add(most_bytes(&state.resident_bytes), 1);
            }
        }
        (quote, footprint)
    }

    /// The longest single operation this unit has completed: what
    /// [`Quote::fits`] holds an unpriced operation to.
    pub fn longest_operation(&self) -> Duration {
        let observed = self
            .prepared_points()
            .map(|point| point.prices().longest())
            .chain(self.points.iter().map(|point| point.build.longest()))
            .chain(self.points.iter().map(|point| point.check.longest()))
            .chain([self.discovering.longest()])
            .chain(self.searching().map(|searching| searching.planning.longest()))
            .fold(self.longest, f64::max);
        let price = self.formation_price.lock().expect("formation price lock");
        Duration::from_secs_f64(observed).max(price.longest())
    }

    /// The unit's next piece of work with its whole price; none when it has
    /// none left. A lead is converted before anything else is measured.
    ///
    /// The piece and its price follow from the unit's own state, and its
    /// compile's from what is live on the device and kept by the store,
    /// which other units' work changes too ([`Rendered`]). So they are
    /// derived once after each change of the unit's state and stand while
    /// every formation the compile's price read does what it did: a
    /// consumer asking every unit before each piece of any pays for the
    /// units whose piece changed.
    pub fn next(&self) -> Option<Work> {
        let Progress::Grounded {
            expired: false,
            phase,
            ..
        } = &self.progress
        else {
            return None;
        };
        if let OfferCache::Cached { work, forming } = &*self.offer.borrow() {
            let formation = self.formation();
            let standing = forming
                .iter()
                .all(|(formable, class)| formation.class(formable) == *class);
            if standing {
                return *work;
            }
        }
        let work = self.offer(phase);
        let forming = match phase {
            SearchPhase::Searching(searching) => searching
                .planned
                .as_ref()
                .map(|piece| {
                    let formation = self.formation();
                    self.compiled_ahead(piece)
                        .into_iter()
                        .map(|formable| {
                            let class = formation.class(&formable);
                            (formable, class)
                        })
                        .collect()
                })
                .unwrap_or_default(),
            SearchPhase::Discovering { .. } => Vec::new(),
        };
        *self.offer.borrow_mut() = OfferCache::Cached { work, forming };
        work
    }

    /// Derive the unit's next piece of work and its price.
    fn offer(&self, phase: &SearchPhase<'a>) -> Option<Work> {
        match phase {
            SearchPhase::Discovering { slots, .. } => {
                let index = undiscovered(&self.points, slots)?;
                // Building a point's inputs is priced at what building them
                // took at the unit's last point discovered, and measuring
                // the defaults at what measuring them has taken at its
                // points, whose samples are sized by time, not by the
                // point's cost. So the cheapest point prices the longer
                // ones before they are built, from the unit's own inputs:
                // what another unit builds says nothing of them. The first
                // point's are unpriced, and discovering the last point
                // also plans the search, which the unit has not run.
                let last = (index + 1..self.points.len()).all(|later| {
                    !discovery_selected(&self.points, later) || slots[later].is_some()
                });
                let built = (0..index).rev().find(|earlier| slots[*earlier].is_some());
                let mut quote = Quote::default();
                quote.add(
                    built.and_then(|earlier| self.points[earlier].build.price()),
                    1,
                );
                quote.add(self.discovering.price(), 1);
                quote.add(None, usize::from(last));
                let mut footprint = Footprint::default();
                footprint.add(most_bytes(&self.points[index].resident_bytes), 1);
                Some(Work {
                    stage: Stage::Discovery,
                    quote,
                    forming: Quote::default(),
                    opportunity: 0.,
                    footprint,
                })
            }
            SearchPhase::Searching(searching) => {
                let incumbent = searching.ledger.incumbent();
                // A piece of a unit whose inputs were given up builds them
                // again first.
                let (rebuilding, rebuilt) = self.rebuild(searching);
                let mut conversion = rebuilt;
                conversion.add(most_bytes(&self.conversion_bytes), 1);
                if let Some(leader) = searching.ledger.leader() {
                    let contender = searching.ledger.contender(leader);
                    return Some(Work {
                        stage: Stage::Promote,
                        quote: self
                            .promotion_quote(searching, incumbent, leader)
                            .and(rebuilding),
                        forming: Quote::default(),
                        opportunity: contender.cost.gain_over(&incumbent.cost),
                        footprint: conversion,
                    });
                }
                // A nominal lead is an observed possible saving. No
                // probability of success is inferred from other candidates.
                let ledger = &searching.ledger;
                let confirm = ledger.nominal().map(|(leader, lead)| Work {
                    stage: Stage::Confirm,
                    quote: self
                        .promotion_quote(searching, incumbent, leader)
                        .and(rebuilding),
                    forming: Quote::default(),
                    opportunity: lead,
                    footprint: conversion,
                });
                // Exploration can recover no more than the incumbent costs.
                let structural = searching.run.search.structural;
                let measure = searching.planned.as_ref().map(|piece| {
                    let challengers = piece.challengers().len();
                    let mut footprint = rebuilt;
                    // Measuring the piece's challengers is one class. Once
                    // observed it is priced per challenger; before, it is
                    // one operation the unit has not seen, whatever the
                    // challengers' number: each leaves when it is measured.
                    match most_bytes(&self.measure_bytes) {
                        Some(price) => footprint.add(Some(price), challengers),
                        None => footprint.add(None, 1),
                    }
                    // The programs its compile forms stay held after it:
                    // their class, once a compile of the unit was observed.
                    let forming = self
                        .compiled_ahead(piece)
                        .iter()
                        .map(Formable::programs)
                        .sum::<usize>();
                    if let Some(price) = self.program_price() {
                        footprint.add(Some(price), forming);
                    }
                    Work {
                        stage: if structural {
                            Stage::Form
                        } else {
                            Stage::Measure
                        },
                        quote: self.measurement_quote(searching, piece).and(rebuilding),
                        forming: self.formation().compile_quote(&self.compiled_ahead(piece)),
                        // Remaining measured cost, an opportunity ceiling rather
                        // than a prediction of the next configuration's gain.
                        opportunity: incumbent.cost.total(),
                        footprint,
                    }
                });
                // Other forms are measured before a nominal lead inside
                // one is resolved.
                if structural {
                    return measure;
                }
                // The unit offers whichever is worth more per second of its
                // price, an unpriced operation taken as in its admission.
                let longest = self.longest_operation().as_secs_f64();
                let rate = |work: &Work| {
                    work.opportunity
                        / (work.quote.priced.as_secs_f64() + longest * work.quote.unpriced as f64)
                            .max(f64::MIN_POSITIVE)
                };
                match (measure, confirm) {
                    (Some(measure), Some(confirm)) if rate(&confirm) > rate(&measure) => {
                        Some(confirm)
                    }
                    (measure, confirm) => measure.or(confirm),
                }
            }
        }
    }

    /// The whole price of forming and measuring `piece`: its compile, each
    /// challenger's admission at the timed points, and the session's
    /// samples. A challenger's active launches are known once it is formed;
    /// its key is forecast from the launches its baseline runs there.
    ///
    /// The session samples every point and key not measured before, and
    /// the served choice once at each point where it samples one: for each
    /// of those slots a calibrating pass and the first round. Every round
    /// after the first is one challenger's: it is still ahead, and its
    /// slots and the served choice's beside them are sampled again. How
    /// many such rounds a challenger takes is not known before they run;
    /// they are priced at their expected number ([`Rates::expected`]),
    /// from how this unit's rounds have come out. Rounds of two
    /// challengers that share a point are priced as if each sampled the
    /// served choice there on its own.
    ///
    /// A challenger's admission (placing it at every timed point, the
    /// reference where it is not yet observed, its own witnesses, their
    /// readback and comparison) is one class of the unit, priced by the
    /// admissions of the unit's challengers so far. The defaults' witnesses
    /// are not of that class: they compare nothing and run only the
    /// workload's rotations, and pricing a challenger by them read 1.5 to
    /// 2 times low. A piece whose challengers are timed first
    /// ([`Sequence`]) is priced by what it does instead: each challenger's
    /// placement, and the witnesses after the rounds of those expected to
    /// be left ahead, from that class's own observations
    /// ([`Admission::quote`]).
    fn measurement_quote(&self, searching: &Searching<'a>, piece: &Piece) -> Quote {
        let formation = self.formation();
        let incumbent = searching.ledger.incumbent();
        let run = &searching.run;
        let mut quote = formation.quote(&self.compiled_ahead(piece));
        // The slots sampled, a challenger's by point and key and the served
        // choice's by point.
        let mut slots = BTreeSet::new();
        let mut beside = BTreeSet::new();
        // The rounds a new comparison takes past its first; none before
        // the unit ran one, and the piece's then are one operation of a
        // class it has not seen.
        let further = searching
            .rates
            .expected(&Tally::default())
            .map(|rounds| rounds - 1.);
        let mut unseen = false;
        // The piece's operations by class, each class added to the quote
        // once: its challengers' admissions, and at each point the first
        // samples and the further ones expected.
        let mut admissions = 0;
        let mut sampled = BTreeMap::<usize, (usize, f64)>::new();
        // `keys`: the challenger's forecast key at each timed point.
        let mut admit = |keys: &dyn Fn(usize) -> LaunchKey| {
            admissions += 1;
            let apart = (0..searching.points.len())
                .map(|point| (point, keys(point)))
                .filter(|(point, key)| *key != incumbent.points[*point].key)
                .collect::<Vec<_>>();
            let fresh = apart
                .iter()
                .filter(|slot| !run.samples.contains_key(*slot))
                .collect::<Vec<_>>();
            // Rounds that read a reused measurement resolve nothing: such a
            // challenger takes the one round that estimates it.
            let further = if fresh.len() == apart.len() {
                further
            } else {
                Some(0.)
            };
            unseen |= further.is_none() && !fresh.is_empty();
            for (point, key) in fresh {
                let first = usize::from(slots.insert((*point, key.clone())))
                    + usize::from(beside.insert(*point));
                let samples = sampled.entry(*point).or_default();
                samples.0 += 2 * first;
                samples.1 += 2. * further.unwrap_or(0.);
            }
        };
        let forecast = |working: &[usize], specialization: &NativeSpecialization| {
            run.keying
                .key(&self.implementation, working.to_vec(), specialization)
        };
        match piece {
            Piece::Whole(specializations) => {
                let reference = &run.search.reference;
                for specialization in specializations {
                    admit(&|point| forecast(&reference[point].key.launches, specialization));
                }
            }
            Piece::Sweep {
                group,
                baseline,
                ready,
                ..
            } => {
                let launches = &run.search.partition.groups[*group].launches;
                for specialization in ready {
                    admit(&|point| {
                        let working = &baseline[point].key.launches;
                        if launches.iter().any(|launch| working.contains(launch)) {
                            forecast(working, specialization)
                        } else {
                            baseline[point].key.clone()
                        }
                    });
                }
            }
        }
        let placements = searching
            .points
            .iter()
            .map(|point| point.prices().placement.price())
            .collect::<Vec<_>>();
        quote = quote.and(
            searching
                .admission
                .quote(&run.sequence, &placements, admissions),
        );
        for (point, (first, further)) in sampled {
            let price = searching.points[point].prices().sample.price();
            quote.add(price, first);
            if price.is_some() {
                quote.expect(price, further);
            }
        }
        quote.add(None, usize::from(unseen));
        // The planning that follows the piece asks the domain for what
        // comes after its challengers: for each of them, as many requests
        // as the unit's search has made for each configuration it found.
        let found = run.search.generated.len().max(1) as f64;
        let requests = (admissions as f64 * run.search.requests as f64 / found).ceil();
        quote.add(searching.planning.price(requests as usize), 1);
        quote
    }

    /// The whole price of converting `leader`: the check of every untimed
    /// point its artifact has not passed, and for a lead not yet resolved,
    /// the session that may resolve it. That session places the leader at
    /// every timed point and the served choice where they run different
    /// work, and samples both there: a calibrating pass, and the rounds
    /// expected of it ([`Rates::expected`]). A leader not yet witnessed at
    /// every timed point is witnessed there in that session, before its
    /// rounds ([`Admission::conversion`]): whether its work at a point was
    /// observed is the unit's evidence there
    /// ([`PreparedPoint::witnessed`]).
    fn promotion_quote(
        &self,
        searching: &Searching<'a>,
        incumbent: &Contender,
        leader: &Configuration,
    ) -> Quote {
        let rate = searching.plan.settings.error_rate;
        let mut quote = Quote::default();
        let contender = searching.ledger.contender(leader);
        let evidence = searching.ledger.evidence(contender);
        if evidence.verdict(rate).is_none() {
            let points = searching
                .points
                .iter()
                .enumerate()
                .map(|(index, point)| {
                    (
                        point.prices(),
                        incumbent.points[index].key != contender.points[index].key,
                    )
                })
                .collect::<Vec<_>>();
            let witnessed = searching
                .points
                .iter()
                .zip(&contender.points)
                .all(|(point, measured)| point.witnessed(&contender.artifact, &measured.key));
            quote = searching.admission.conversion(
                &points,
                witnessed,
                searching.rates.expected(&evidence),
            );
        }
        // The check of each untimed point is a class, and the unit's checks
        // are one kind of work: a point whose check was not observed is
        // priced by the unit's checks that were, and before the unit has
        // run any they are one thing not known, not one for each point. A
        // unit of twelve untimed points was held to twelve times the
        // longest operation of any kind in the load for a conversion that
        // takes 0.08 s, and served its default with a measured lead.
        if !searching.covered.contains(&contender.artifact) {
            let observed = searching
                .untimed
                .iter()
                .filter_map(|index| self.points[*index].check.price())
                .collect::<Vec<_>>();
            let nearest = (!observed.is_empty())
                .then(|| observed.iter().sum::<f64>() / observed.len() as f64);
            let mut unseen = 0;
            for index in &searching.untimed {
                match self.points[*index].check.price().or(nearest) {
                    Some(price) => quote.add(Some(price), 1),
                    None => unseen += 1,
                }
            }
            quote.add(None, unseen);
        }
        // A leader that gave up its kernel is formed again: from the
        // programs the unit holds, or by one compile.
        if searching.ledger.kernel(leader).is_none() {
            quote = quote.and(self.formation().quote(&self.programs.formables(
                &self.implementation,
                std::slice::from_ref(&contender.specialization),
                &[],
            )));
        }
        quote
    }

    /// Run the unit's next piece ([`UnitSearch::next`]) before `before`,
    /// keeping the served choice and completed evidence on interruption.
    pub fn perform(
        &mut self,
        source: &mut dyn PointSource<'a>,
        before: Option<Instant>,
    ) -> Result<Performed, TuneError> {
        let deadline = Deadline::new(before);
        let work = self
            .next()
            .expect("a unit performs the work it named as its next");
        self.invalidate_offer();
        let began = Instant::now();
        let before = self.spent();
        // The piece's raises are those recorded from here to its end.
        self.raises();
        // What the piece holds is read from the ledgers' high-water marks,
        // started again here: what it took and gave back within itself is
        // seen.
        self.charges.device().restart_high_water();
        if let Some(ground) = self.ground() {
            ground.validator.restart_retained_high_water();
        }
        let mut host = ProcessMemory::footprint_now();
        let host_began = host;
        // What the ledgers count as the piece begins: what they rise by
        // within it is over this.
        let ledgers = |unit: &Self| {
            (
                (unit.charges.device().allocated(), unit.charges.device().high_water()),
                unit.ground().map_or((0, 0), |ground| {
                    (
                        ground.validator.retained_bytes(),
                        ground.validator.retained_high_water(),
                    )
                }),
            )
        };
        let (usage_began, (retained_began, _)) = ledgers(self);
        let began_bytes = self.held();
        let discovered = match &self.progress {
            Progress::Grounded {
                phase: SearchPhase::Discovering { slots, .. },
                ..
            } => undiscovered(&self.points, slots),
            _ => None,
        };
        let challengers = self
            .searching()
            .and_then(|searching| searching.planned.as_ref())
            .map_or(0, |piece| piece.challengers().len());
        // A piece whose inputs the device's memory limit refused ends
        // there, its point priced at what the build demanded: the piece is
        // offered again at that price ([`build_point`]).
        let mut resident = self.held();
        let mut resident_footprint = None;
        let attempted = (|| -> Result<(bool, bool), WorkError<TuneError>> {
            deadline.check(Duration::ZERO)?;
            let Self {
                charges,
                module,
                entry,
                bindings,
                statics,
                cpu,
                backend,
                implementation,
                logical,
                default,
                reference,
                fell_back_to_reference,
                points,
                served,
                programs,
                clock,
                progress,
                discovering,
                longest,
                formation_price,
                time,
                forming,
                replanning,
                ..
            } = self;
            let Progress::Grounded { ground, phase, .. } = progress else {
                return Ok((false, false));
            };
            match phase {
                SearchPhase::Discovering {
                    plan,
                    surveyor,
                    slots,
                } => {
                    if ground.reference.is_none() {
                        let forming_ref = Instant::now();
                        let ref_kernel = NativePrepared::prepare_implementation(
                            charges.device(),
                            module,
                            *entry,
                            logical,
                            bindings.clone(),
                            reference.clone(),
                            *cpu,
                            implementation.implementation().clone(),
                        )
                        .map_err(|error| {
                            TuneError::DefaultUnusable(Exclusion::Formation(prepare_message(error)))
                        })
                        .and_then(|ref_kernel| {
                            serving(ref_kernel, served).map_err(TuneError::DefaultUnusable)
                        })?;
                        time.forming_seconds += forming_ref.elapsed().as_secs_f64();
                        ground.validator.set_reference(&ref_kernel);
                        ground.reference = Some(ref_kernel);
                    }
                    let restored_footprint = ProcessMemory::footprint_now();
                    host = host.max(restored_footprint);
                    resident = held_with(charges, Some(ground));
                    resident_footprint = restored_footprint;
                    let plan = plan
                        .as_ref()
                        .expect("a unit is given its plan before its optional work");
                    let Some((inputs, footprint)) = discover_point(
                        charges,
                        implementation,
                        logical,
                        default,
                        reference,
                        fell_back_to_reference,
                        programs,
                        points,
                        ground,
                        plan,
                        surveyor,
                        slots,
                        discovering,
                        time,
                        source,
                        deadline,
                    )?
                    else {
                        return Ok((false, false));
                    };
                    if undiscovered(points, slots).is_none() {
                        deadline.check(Duration::ZERO)?;
                        let planning = Instant::now();
                        let opened = open_search(
                            implementation,
                            *backend,
                            statics,
                            default,
                            charges,
                            clock,
                            points,
                            ground,
                            plan,
                            slots,
                        );
                        *longest = longest.max(planning.elapsed().as_secs_f64());
                        *phase = SearchPhase::Searching(Box::new(opened?));
                    }
                    // Its inputs, once built, are resident: what the
                    // defaults' measurement adds is over them.
                    resident = inputs;
                    resident_footprint = footprint;
                    Ok((true, false))
                }
                SearchPhase::Searching(searching) => {
                    let restored = restore_points(
                        charges,
                        &ground.validator,
                        points,
                        time,
                        searching,
                        source,
                        deadline,
                    )?;
                    let restored_footprint = ProcessMemory::footprint_now();
                    host = host.max(restored_footprint);
                    resident = held_with(charges, Some(ground));
                    resident_footprint = restored_footprint;
                    if !restored {
                        return Ok((false, false));
                    }
                    let formation = Formation {
                        charges,
                        module,
                        entry: *entry,
                        logical,
                        bindings,
                        cpu: *cpu,
                        implementation,
                        default,
                        served,
                        price: formation_price,
                    };
                    if matches!(work.stage, Stage::Promote | Stage::Confirm) {
                        let conversion = if work.stage == Stage::Promote {
                            Conversion::Promote
                        } else {
                            Conversion::Confirm
                        };
                        Ok((
                            true,
                            promote_leader(
                                &formation,
                                programs,
                                points,
                                ground,
                                searching,
                                time,
                                forming,
                                source,
                                conversion,
                                deadline,
                            )?,
                        ))
                    } else {
                        measure_piece(
                            &formation,
                            programs,
                            searching,
                            time,
                            forming,
                            replanning,
                            deadline,
                        )?;
                        Ok((true, false))
                    }
                }
            }
        })();
        let (built, promoted) = match attempted {
            Ok(performed) => performed,
            Err(WorkError::Expired) => {
                if let Progress::Grounded { expired, .. } = &mut self.progress {
                    *expired = true;
                }
                (false, false)
            }
            Err(WorkError::Failed(error)) => return Err(error),
        };
        // What the piece formed and no longer needs leaves the device with
        // it: only the served choice and a leader keep their kernels.
        if built && work.stage != Stage::Discovery {
            if let Progress::Grounded {
                phase: SearchPhase::Searching(searching),
                ..
            } = &mut self.progress
            {
                // A conversion changed what the challengers are ranked
                // against: its leader's standing, measurement and rounds,
                // or the served choice.
                if matches!(work.stage, Stage::Promote | Stage::Confirm) {
                    let replanning = Instant::now();
                    searching.ledger.rerank();
                    self.replanning += replanning.elapsed().as_secs_f64();
                }
                let releasing = Instant::now();
                searching.ledger.release();
                self.releasing += releasing.elapsed().as_secs_f64();
            }
        }
        // One reading ends the piece: it is the last the peak is taken
        // over and what was held when the piece ended, so the peak is never
        // below the end whatever other threads did between two readings.
        let ended = ProcessMemory::footprint_now();
        host = host.max(ended);
        // Where the device's allocations are in the footprint, what the
        // piece placed and released between those readings is footprint
        // it held: the ledgers' own high-water marks say how much.
        let ((_, high_water), (_, retained_most)) = ledgers(self);
        let rise = high_water
            .saturating_sub(usage_began.0)
            .saturating_add(retained_most.saturating_sub(retained_began));
        let host = footprint_peak(self.charges.device(), host_began, host, rise);
        let memory = PieceMemory {
            began_bytes,
            peak_bytes: held_bytes(
                self.charges.device(),
                self.charges.device().high_water(),
                self.ground()
                    .map_or(0, |ground| ground.validator.retained_high_water()),
                host,
            ),
            ended_bytes: held_bytes(
                self.charges.device(),
                self.charges.device().allocated(),
                self.ground()
                    .map_or(0, |ground| ground.validator.retained_bytes()),
                ended,
            ),
            ledger_peak_bytes: self.charges.device().high_water()
                + self
                    .ground()
                    .map_or(0, |ground| ground.validator.retained_high_water()),
            resident_footprint,
        };
        // What the piece's operations added beyond the inputs it kept
        // resident.
        let operations = memory.peak_bytes.saturating_sub(resident);
        match work.stage {
            // The refused point was priced as its build was refused, and
            // the piece's operations did not run.
            _ if !built => {}
            Stage::Discovery => {
                let index = discovered.expect("discovery discovers a point");
                self.points[index].resident_bytes.observe(memory.added() as f64);
            }
            Stage::Form | Stage::Measure => self
                .measure_bytes
                .observe(operations as f64 / challengers.max(1) as f64),
            Stage::Promote | Stage::Confirm => self.conversion_bytes.observe(operations as f64),
        }
        if built {
            self.largest_bytes = Some(self.largest_bytes.unwrap_or(0).max(operations));
        }
        Ok(Performed {
            stage: work.stage,
            quote: work.quote,
            actual: began.elapsed(),
            interrupted: self.is_expired(),
            spent: self.spent().since(before),
            raises: self.raises(),
            promoted,
            footprint: work.footprint,
            memory,
        })
    }

    /// The unit's complete record as it stands: its served choice, every
    /// configuration reached with its measurements, and the evidence. Legal
    /// at every instant from [`UnitSearch::prepare_defaults`] on.
    pub fn terminal(&self) -> Result<TuningResult, TuneError> {
        self.terminal_with(false)
    }

    /// Final record when optional work has stopped (including budget expiry):
    /// promotes the best already-measured, numerically-validated faster
    /// contender (`ledger.resolved`, or `ledger.nominal` when still on
    /// canonical defaults) so expiry never discards a validated speedup.
    pub fn terminal_best(&self) -> Result<TuningResult, TuneError> {
        self.terminal_with(true)
    }

    fn terminal_with(&self, promote_best: bool) -> Result<TuningResult, TuneError> {
        let Progress::Grounded { ground, phase, .. } = &self.progress else {
            return Err(TuneError::Declaration(
                "canonical defaults were not prepared before their record".into(),
            ));
        };
        let mut time = self.time.clone();
        time.reference_seconds = ground.validator.reference_seconds();
        let searching = match phase {
            SearchPhase::Discovering { slots, .. } => {
                return Ok(self.unit.census(
                    point_records(&self.points),
                    &self.default,
                    self.fell_back_to_reference,
                    ground,
                    slots
                        .iter()
                        .flatten()
                        .map(|timed| timed.defaults.clone())
                        .collect(),
                    time,
                ));
            }
            SearchPhase::Searching(searching) => searching,
        };
        time.validating_seconds += searching
            .points
            .iter()
            .map(|point| point.validation_seconds())
            .sum::<f64>();
        let ledger = &searching.ledger;
        let default = &ground.kernel.artifact().0;
        let incumbent = if promote_best {
            ledger.best_for_expiry(default, |contender| {
                ground.validator.validated_at(
                    &contender.artifact,
                    contender.specialization == self.reference,
                    self.points.iter().map(|point| point.spec.label.as_str()),
                )
            })
        } else {
            ledger.incumbent()
        };
        let mut served = ledger.served.clone();
        let chosen_cfg = Configuration::of(&incumbent.specialization);
        if !served.contains(&chosen_cfg) {
            served.push(chosen_cfg);
        }
        let search = &searching.run.search;
        let method = TuningMethod::Search {
            groups: search.partition.groups.len(),
            candidates: search.generated.len(),
            // The search's own word: a unit with no piece planned that has
            // not exhausted its domain stopped short, and is not complete.
            complete: search.exhausted(),
        };
        let mut result = self.unit.result(
            // Every completed observation is retained, nonwinners' and
            // partial untimed scopes' too. Their presence makes no
            // configuration eligible.
            Records {
                points: point_records(&self.points),
                records: ledger.records(&ground.validator),
                served,
                observations: ground.validator.observations(),
            },
            &incumbent.specialization,
            method,
            time,
            ground.kernel.launch_programs(),
        );
        // The native default (or reference fallback) qualifies nothing.
        let promoted = incumbent.artifact != *default;
        if !promoted {
            result.disposition = fallback_disposition(self.fell_back_to_reference, default.clone());
        }
        result.coverage = (promoted || ledger.failed > 0).then(|| CoverageCheck {
            outcome: if promoted {
                CoverageOutcome::Passed
            } else {
                CoverageOutcome::Failed
            },
            failed: ledger.failed,
        });
        Ok(result)
    }

    /// Update objective weights, rescoring all retained per-point contender
    /// measurements against the new objective and reranking contenders.
    pub fn reweigh(&mut self, weights: &[f64]) -> Result<bool, TuneError> {
        let Progress::Grounded {
            phase: SearchPhase::Searching(searching),
            ..
        } = &mut self.progress
        else {
            return Ok(false);
        };
        if weights.len() != self.points.len()
            || weights
                .iter()
                .any(|weight| !weight.is_finite() || *weight < 0.)
        {
            return Ok(false);
        }
        if self
            .points
            .iter()
            .zip(weights)
            .all(|(point, weight)| point.spec.weight == *weight)
        {
            return Ok(true);
        }
        for (point, weight) in self.points.iter_mut().zip(weights) {
            point.spec.weight = *weight;
        }
        for (point, index) in searching.points.iter_mut().zip(&searching.timed) {
            point.reweigh(weights[*index]);
        }
        let weights: Vec<f64> = searching.points.iter().map(|point| point.weight).collect();
        let search_reweighed = searching.run.search.reweigh(weights);
        let weighing = Weighing::of(&searching.points);
        searching.ledger.rescore(&weighing, &searching.canonical);
        let planned = if search_reweighed {
            searching.planned = None;
            if !searching.run.search.exhausted() {
                Some(plan_next(
                    &self.implementation,
                    &self.charges,
                    &mut searching.run,
                    &mut searching.planning,
                ))
            } else {
                None
            }
        } else {
            None
        };
        self.invalidate_offer();
        if let Some(planned) = planned {
            if let Progress::Grounded {
                phase: SearchPhase::Searching(searching),
                ..
            } = &mut self.progress
            {
                searching.planned = planned?;
            }
        }
        Ok(true)
    }

    /// All selected baseline points have been measured.
    pub fn discovered(&self) -> bool {
        self.searching().is_some()
    }

    /// The defaults' measurements at the points discovered so far: what
    /// the unit's default service is known to take.
    pub fn service_measurements(&self) -> Vec<PointMeasurement> {
        match &self.progress {
            Progress::Ungrounded { .. } => Vec::new(),
            Progress::Grounded {
                phase: SearchPhase::Discovering { slots, .. },
                ..
            } => slots
                .iter()
                .flatten()
                .map(|timed| timed.defaults.clone())
                .collect(),
            Progress::Grounded {
                phase: SearchPhase::Searching(searching),
                ..
            } => searching.canonical.clone(),
        }
    }

    /// Where the unit's tuning stands.
    pub fn standing(&self) -> Standing {
        match self.searching() {
            None => Standing {
                cost: 1.,
                measured: 0,
                generated: 1,
                requests: 0,
                declared: None,
                exhausted: false,
                programs: self.programs.formed(),
                forming_seconds: self.time.forming_seconds,
            },
            Some(searching) => Standing {
                cost: searching.ledger.incumbent().cost.total().min(1.),
                measured: searching.ledger.order.len(),
                generated: 1 + searching.run.search.generated.len(),
                requests: searching.run.search.requests,
                declared: Some(searching.run.search.declared()),
                exhausted: searching.planned.is_none() && searching.run.search.exhausted(),
                programs: self.programs.formed(),
                forming_seconds: self.time.forming_seconds,
            },
        }
    }

    /// Measure and validate the work every admissible configuration that
    /// runs work of its own runs at each point, once (development): the
    /// domain the caller named ([`SurveyPlan`], [`SurveyDomain`]).
    pub fn survey(
        mut self,
        source: &mut dyn PointSource<'a>,
        plan: SurveyPlan,
    ) -> Result<TuningResult, TuneError> {
        self.prepare_defaults(source)?;
        let Progress::Grounded { ground, .. } = self.progress else {
            return Err(TuneError::Declaration(
                "canonical defaults were not prepared before their record".into(),
            ));
        };
        // A survey builds and times every point whatever it costs.
        let records = point_records(&self.points);
        let mut points = Vec::with_capacity(self.points.len());
        for (index, state) in self.points.iter().enumerate() {
            let spec = &state.spec;
            let began = Instant::now();
            let inputs = source.build(index).map_err(|error| TuneError::Inputs {
                point: spec.label.clone(),
                detail: error.to_string(),
            })?;
            let point = TuningPoint::new(spec, inputs)?
                .timed(&self.charges)
                .map_err(|error| TuneError::Inputs {
                    point: spec.label.clone(),
                    detail: error.to_string(),
                })?;
            self.time.building_seconds += began.elapsed().as_secs_f64();
            points.push(ground.validator.point(point)?);
        }
        let domain = SurveyDomain::of(
            &self.implementation,
            &self.statics,
            &self.default,
            point_shapes(self.charges.device(), &self.logical, &points)?,
        )?;
        // The record names the domain surveyed.
        self.unit.parameters = entry_parameters(&domain.implementation);
        let formation = Formation {
            charges: &self.charges,
            module: &self.module,
            entry: self.entry,
            logical: &self.logical,
            bindings: &self.bindings,
            cpu: self.cpu,
            implementation: &self.implementation,
            default: &self.default,
            served: &self.served,
            price: &self.formation_price,
        };
        let tuned = Tuned {
            formation: &formation,
            domain: &domain,
            statics: &self.statics,
            default: &self.default,
            requirement: &self.unit.requirement,
            ground: &ground,
        };
        let (configurations, overall, method, time) =
            tuned.survey(&points, plan, &mut |progress| source.surveyed(progress))?;
        let mut result =
            self.unit.result(configurations, &overall, method, time, ground.kernel.launch_programs());
        result.points = records;
        result.time.building_seconds += self.time.building_seconds;
        result.time.forming_seconds += self.time.forming_seconds;
        result.time.reference_seconds += ground.validator.reference_seconds();
        Ok(result)
    }
}

/// The bytes held now ([`held_bytes`]).
fn held_with(charges: &Charges, ground: Option<&Ground>) -> u64 {
    held_bytes(
        charges.device(),
        charges.device().allocated(),
        ground.map_or(0, |ground| ground.validator.retained_bytes()),
        ProcessMemory::footprint_now(),
    )
}

/// The next discovery point: the first whose defaults are unmeasured.
fn undiscovered(points: &[PointState], slots: &[Option<Timed<'_>>]) -> Option<usize> {
    (0..points.len()).find(|index| discovery_selected(points, *index) && slots[*index].is_none())
}

/// Build again the inputs of every timed point that gave its own up,
/// for the piece about to run. Each build is observed in its point's
/// classes, seconds and bytes: what the piece was quoted. False when
/// the device's memory limit refused a build ([`build_point`]): the
/// piece cannot run.
fn restore_points<'a>(
    charges: &Charges,
    validator: &Validator,
    points: &mut [PointState],
    time: &mut TuningTime,
    searching: &mut Searching<'a>,
    source: &mut dyn PointSource<'a>,
    deadline: Deadline,
) -> Result<bool, WorkError<TuneError>> {
    let device = charges.device();
    let held = || {
        held_bytes(
            device,
            device.allocated(),
            validator.retained_bytes(),
            ProcessMemory::footprint_now(),
        )
    };
    for (point, &index) in searching.points.iter_mut().zip(&searching.timed) {
        if point.resident() {
            continue;
        }
        deadline.check(Duration::ZERO)?;
        let before = held();
        let building = Instant::now();
        let state = &mut points[index];
        let Some(built_point) = build_point(
            charges,
            source,
            &state.spec,
            index,
            &mut state.resident_bytes,
        )?
        else {
            return Ok(false);
        };
        let built = building.elapsed().as_secs_f64();
        state.build.observe(built);
        time.building_seconds += built;
        validator.restore(point, built_point)?;
        state.resident_bytes.observe(held().saturating_sub(before) as f64);
    }
    Ok(true)
}

/// Build the next discovery point and measure the defaults there. Returns
/// what was held once the point's inputs were built, and none when the
/// device refused the point's build ([`build_point`]) or the measurement of
/// its defaults ([`Exclusion::Refused`]): nothing was measured, and the
/// point is priced at what the piece demanded.
#[allow(clippy::too_many_arguments)]
fn discover_point<'a>(
    charges: &Charges,
    implementation: &OnDevice,
    logical: &LogicalEntry,
    default: &mut NativeSpecialization,
    reference: &NativeSpecialization,
    fell_back_to_reference: &mut bool,
    programs: &mut Programs,
    points: &mut [PointState],
    ground: &mut Ground,
    plan: &UnitPlan,
    surveyor: &mut PointSurveyor,
    slots: &mut [Option<Timed<'a>>],
    discovering: &mut Observed,
    time: &mut TuningTime,
    source: &mut dyn PointSource<'a>,
    deadline: Deadline,
) -> Result<Option<(u64, Option<u64>)>, WorkError<TuneError>> {
    let index = undiscovered(points, slots).expect("discovery has an unmeasured point");
    // What the device's storage can take as the piece begins: a refusal
    // within it is priced from what the piece took of it.
    let before = charges
        .device()
        .room(seismic_topology::Contract::DeviceOnly);
    let building = Instant::now();
    let state = &mut points[index];
    let Some(point) = build_point(
        charges,
        source,
        &state.spec,
        index,
        &mut state.resident_bytes,
    )?
    else {
        return Ok(None);
    };
    let built = building.elapsed().as_secs_f64();
    let resident = held_with(charges, Some(ground));
    let resident_footprint = ProcessMemory::footprint_now();
    state.build.observe(built);
    time.building_seconds += built;
    for args in &point.rotation {
        ground.kernel.shape(&args.values()).map_err(|error| {
            TuneError::DefaultUnusable(Exclusion::Execution(format!(
                "at point `{}`: {error}",
                point.label
            )))
        })?;
    }
    let mut point = ground.validator.point(point)?;
    let shape = point_shapes(charges.device(), logical, std::slice::from_ref(&point))?.remove(0);
    // The defaults' time here is the unit of every time the unit
    // records and the point's weight in what it optimises: the median
    // of three samples, the fewest whose median one sample cannot
    // move, whatever that sample read.
    let options = Sampling {
        samples: 3,
        min_sample_seconds: plan.min_sample_seconds,
    };
    let measuring = Instant::now();
    let measured = surveyor.measure(
        implementation,
        &ground.kernel,
        std::slice::from_ref(&point),
        default,
        &options,
        &plan.settings,
        None,
        deadline,
    );
    let defaults = match measured {
        Ok(mut defaults) => defaults.remove(0),
        // The point's inputs fit, but what measuring its defaults needs
        // beside them does not: as a refused build, the point is priced
        // at the piece's demand and offered again.
        Err(WorkError::Expired) => {
            point.release();
            source.release(index);
            return Err(WorkError::Expired);
        }
        Err(WorkError::Failed(Exclusion::Refused {
            required,
            available,
        })) => {
            let taken = before.saturating_sub(available);
            points[index]
                .resident_bytes
                .observe(taken.saturating_add(required) as f64);
            point.release();
            source.release(index);
            return Ok(None);
        }
        Err(WorkError::Failed(Exclusion::Validation { .. })) if *default != *reference => {
            // Hardware-optimal default failed numerical admission under this
            // caller's policy (e.g., F16 activations or strict alpha): fall
            // back cleanly to the validation reference oracle as the baseline.
            let ref_kernel = ground
                .reference
                .as_ref()
                .expect("reference prepared before discovery")
                .clone();
            ref_kernel
                .hand_off()
                .map_err(|error| TuneError::Handoff(error.to_string()))?;
            ground.kernel = ref_kernel;
            *default = reference.clone();
            *fell_back_to_reference = true;
            programs.grounded(implementation, default, &ground.kernel);
            match surveyor.measure(
                implementation,
                &ground.kernel,
                std::slice::from_ref(&point),
                default,
                &options,
                &plan.settings,
                None,
                deadline,
            ) {
                Ok(mut defaults) => defaults.remove(0),
                Err(WorkError::Expired) => {
                    point.release();
                    source.release(index);
                    return Err(WorkError::Expired);
                }
                Err(WorkError::Failed(Exclusion::Refused {
                    required,
                    available,
                })) => {
                    let taken = before.saturating_sub(available);
                    points[index]
                        .resident_bytes
                        .observe(taken.saturating_add(required) as f64);
                    point.release();
                    source.release(index);
                    return Ok(None);
                }
                Err(WorkError::Failed(exclusion)) => {
                    return Err(TuneError::DefaultUnusable(exclusion).into());
                }
            }
        }
        Err(WorkError::Failed(exclusion)) => {
            return Err(TuneError::DefaultUnusable(exclusion).into());
        }
    };
    let measured = measuring.elapsed().as_secs_f64();
    discovering.observe(measured);
    time.measuring_seconds += measured;
    slots[index] = Some(Timed {
        point,
        defaults,
        shape,
    });
    Ok(Some((resident, resident_footprint)))
}

/// Every discovery point is measured: fix the objective and plan the
/// search over it. The other served points remain numerical witnesses
/// without timing demand.
#[allow(clippy::too_many_arguments)]
fn open_search<'a>(
    implementation: &OnDevice,
    backend: seismic_lang::registry::BackendName,
    statics: &NativeSpecialization,
    default: &NativeSpecialization,
    charges: &Charges,
    clock: &ClockSlot,
    point_states: &[PointState],
    ground: &Ground,
    plan: &UnitPlan,
    slots: &mut Vec<Option<Timed<'a>>>,
) -> Result<Searching<'a>, TuneError> {
    let records = point_records(point_states);
    let shapes: Vec<PointShape> = slots
        .iter()
        .flatten()
        .map(|timed| timed.shape.clone())
        .collect();
    let weights: Vec<f64> = slots
        .iter()
        .enumerate()
        .filter_map(|(index, slot)| slot.as_ref().map(|_| records[index].weight))
        .collect();
    let canonical: Vec<PointMeasurement> = slots
        .iter()
        .flatten()
        .map(|timed| timed.defaults.clone())
        .collect();
    let (mut run, canonical) = open_run(
        implementation,
        backend,
        statics,
        default,
        charges,
        clock,
        &shapes,
        &weights,
        plan,
        canonical,
    )?;
    let mut planning = Linear::default();
    let planned = plan_next(implementation, charges, &mut run, &mut planning)?;
    // Both `open_run` and initial planning succeeded: consume `slots`
    // infallibly so a failure above leaves discovery untouched.
    let mut timed = Vec::new();
    let mut points = Vec::new();
    let mut untimed = Vec::new();
    for (index, slot) in std::mem::take(slots).into_iter().enumerate() {
        match slot {
            Some(Timed { mut point, .. }) => {
                point.reweigh(records[index].weight);
                timed.push(index);
                points.push(point);
            }
            None => untimed.push(index),
        }
    }
    let cost = Weighing::of(&points).cost(&canonical, &canonical);
    Ok(Searching {
        plan: plan.clone(),
        ledger: Ledger::new(
            default,
            ground.kernel.clone(),
            canonical.clone(),
            cost,
            plan.settings.clone(),
        ),
        points,
        timed,
        untimed,
        covered: BTreeSet::new(),
        canonical,
        run,
        planned,
        admission: Admission::default(),
        rates: Rates::default(),
        planning,
    })
}

/// The search of a unit whose defaults are measured, and their
/// measurement as the search keys it: over the groups of launches that
/// run together where launches are formed separately, over the one
/// group of the whole program where it is formed whole. Stored results
/// are not search inputs.
#[allow(clippy::too_many_arguments)]
fn open_run(
    implementation: &OnDevice,
    backend: seismic_lang::registry::BackendName,
    statics: &NativeSpecialization,
    default: &NativeSpecialization,
    charges: &Charges,
    clock: &ClockSlot,
    shapes: &[PointShape],
    weights: &[f64],
    plan: &UnitPlan,
    mut canonical: Vec<PointMeasurement>,
) -> Result<(Run, Vec<PointMeasurement>), TuneError> {
    if implementation.launch_scoped()
        && !matches!(
            backend,
            seismic_lang::registry::BackendName::Metal | seismic_lang::registry::BackendName::Cuda
        )
    {
        return Err(TuneError::Declaration(format!(
            "launch-scoped native tuning is not yet available on `{}`",
            backend.as_str(),
        )));
    }
    let (partition, keying) = search_plan(implementation, statics, shapes)?;
    // The defaults' measurement, keyed as the search keys its own.
    for measured in &mut canonical {
        measured.key = keying.key(implementation, measured.key.launches.clone(), default);
    }
    // A point with the same active launches and parameters runs the
    // same work under every candidate: its measurement is reused. A
    // conversion's session reuses none.
    let samples = canonical
        .iter()
        .enumerate()
        .map(|(point, measurement)| ((point, measurement.key.clone()), measurement.clone()))
        .collect();
    Ok((
        Run {
            search: GroupSearch::new(
                partition,
                default.clone(),
                canonical.clone(),
                weights.to_vec(),
                plan.start.clone(),
            ),
            keying,
            outputs: OutputPool::new(charges.clone()),
            samples,
            shuffle: Shuffle::default(),
            clock: clock.clone(),
            sequence: Sequence::default(),
        },
        canonical,
    ))
}

/// Plan the next challenger work of `run`.
fn plan_next(
    implementation: &OnDevice,
    charges: &Charges,
    run: &mut Run,
    planning: &mut Linear,
) -> Result<Option<Piece>, TuneError> {
    let Run { search, keying, .. } = run;
    // Planning asks the declared domain for assignments, admissible or
    // not, and what it takes follows how many it asks: observed as one
    // call with its requests, the class the next piece's planning is
    // priced by.
    let (began, asked) = (Instant::now(), search.requests);
    let planned = search.plan(&Declared {
        implementation,
        keying,
    });
    planning.observe(search.requests - asked, began.elapsed().as_secs_f64());
    let mut planned = planned?;
    // A sweep's chunk shares one compile among its challengers. A CPU
    // unit compiles nothing (its kernels are in the binary), so its
    // pieces measure one challenger each: a chunk would only take the
    // device from every other unit for its whole session and, cut off
    // at the deadline, keep none of its challengers. Its matched rounds
    // sample the served choice beside each challenger either way. On an
    // EPYC 9V45 a 12-challenger dense_expand chunk of gemma-4-e2b,
    // priced 21 s from the default's samples, ran 39 s to the cutoff
    // without completing a round (its single-participant challengers
    // sample 7 s at 512 rows) and recorded nothing.
    if matches!(charges.device().kind, crate::backends::OpenedKind::Cpu(_)) {
        if let Some(piece) = &mut planned {
            piece.keep_first();
        }
    }
    Ok(planned)
}

/// Form the planned challengers, measure and admit them at the timed points,
/// and plan the next piece. Each is recorded, whatever it measures.
fn measure_piece<'a>(
    formation: &Formation<'_>,
    programs: &mut Programs,
    searching: &mut Searching<'a>,
    time: &mut TuningTime,
    forming: &mut f64,
    replanning: &mut f64,
    deadline: Deadline,
) -> Result<(), WorkError<TuneError>> {
    let piece = searching
        .planned
        .take()
        .expect("a measurement performs a planned piece");
    let compiled = formation.price.lock().expect("formation price lock").total();
    let weighing = Weighing::of(&searching.points);
    let mut piece_forming = 0.;
    let mut piece_measuring = 0.;
    let Searching {
        plan,
        points,
        ledger,
        run,
        admission,
        rates,
        ..
    } = searching;
    let performed = run.perform(
        piece,
        programs,
        formation,
        points,
        &plan.settings,
        plan.min_sample_seconds,
        rates,
        &weighing,
        ledger,
        admission,
        &mut piece_forming,
        &mut piece_measuring,
        deadline,
    );
    let compiled = formation.price.lock().expect("formation price lock").total() - compiled;
    time.forming_seconds += piece_forming;
    *forming += (piece_forming - compiled).max(0.);
    time.measuring_seconds += piece_measuring;
    let replanning_began = Instant::now();
    let replanned = performed.and_then(|()| {
        deadline.check(Duration::ZERO)?;
        searching.planned = plan_next(
            formation.implementation,
            formation.charges,
            &mut searching.run,
            &mut searching.planning,
        )?;
        Ok(())
    });
    *replanning += replanning_began.elapsed().as_secs_f64();
    replanned
}

/// Convert the leader: give its comparison with the served choice the
/// matched rounds it lacks to resolve, and once its lead is resolved,
/// check it at the untimed points and serve it. Whether it was
/// promoted; what the rounds showed is recorded either way.
#[allow(clippy::too_many_arguments)]
fn promote_leader<'a>(
    formation: &Formation<'_>,
    programs: &mut Programs,
    point_states: &mut [PointState],
    ground: &Ground,
    searching: &mut Searching<'a>,
    time: &mut TuningTime,
    forming: &mut f64,
    source: &mut dyn PointSource<'a>,
    conversion: Conversion,
    deadline: Deadline,
) -> Result<bool, WorkError<TuneError>> {
    let implementation = formation.implementation;
    let Searching {
        plan,
        points,
        untimed,
        covered,
        canonical,
        ledger,
        run,
        rates,
        ..
    } = searching;
    let leader = match conversion {
        Conversion::Promote => ledger.leader(),
        Conversion::Confirm => ledger.nominal().map(|(leader, _)| leader),
    }
    .expect("a conversion converts the leader its work named")
    .clone();
    // A leader that gave up its kernel is formed again; one that can
    // no longer be formed is recorded so and gives way to the next.
    if ledger.kernel(&leader).is_none() {
        let specialization = ledger.contender(&leader).specialization.clone();
        let compiled = formation.price.lock().expect("formation price lock").total();
        let began = Instant::now();
        let formed = programs
            .form(formation, &[specialization], &[])?
            .pop()
            .expect("one configuration was formed");
        let piece_forming = began.elapsed().as_secs_f64();
        let mut price = formation.price.lock().expect("formation price lock");
        let compiled = price.total() - compiled;
        // Its record states how it was first formed, not this.
        price.calls.clear();
        drop(price);
        time.forming_seconds += piece_forming;
        *forming += (piece_forming - compiled).max(0.);
        match formed {
            Ok(kernel) => ledger.hold(&leader, kernel),
            Err(exclusion) => {
                ledger.reject(&leader, exclusion);
                return Ok(false);
            }
        }
    }
    let keying = &run.keying;
    let kernel = ledger
        .kernel(&leader)
        .cloned()
        .expect("the leader holds its kernel");
    let leading = ledger.contender(&leader).specialization.clone();
    let rate = plan.settings.error_rate;
    let before = ledger.evidence(ledger.contender(&leader));
    if before.verdict(rate).is_none() {
        let began = Instant::now();
        let served = ledger.incumbent();
        let (served_kernel, served_points) = (
            ledger.incumbent_kernel().clone(),
            served.points.clone(),
        );
        // Nothing is reused: every point that tells the two apart is
        // sampled in every round, so the rounds are evidence.
        let compared = measure_matched(
            &|working, specialization| keying.key(implementation, working, specialization),
            &[Candidate {
                specialization: leading.clone(),
                kernel: kernel.clone(),
                evidence: before,
            }],
            &Incumbent {
                specialization: &served.specialization,
                kernel: &served_kernel,
                points: &served_points,
            },
            points,
            Matching {
                deadline,
                settings: &plan.settings,
                min_sample_seconds: plan.min_sample_seconds,
                rates,
                shuffle: &mut run.shuffle,
                clock: &run.clock,
                sequence: &mut run.sequence,
            },
            None,
            &served_points,
            None,
            &mut run.outputs,
            // It is no longer new to the unit: it is witnessed where it
            // has not been, before its rounds, and its placement is
            // repeated.
            None,
        )
        .pop()
        .expect("one challenger was compared");
        time.measuring_seconds += began.elapsed().as_secs_f64();
        let served = ledger.incumbent.clone();
        match compared {
            Err(exclusion) => {
                ledger.reject(&leader, exclusion);
                return Ok(false);
            }
            Ok(None) => return Err(WorkError::Expired),
            Ok(Some((measured, evidence))) => {
                let contender = ledger.contender_mut(&leader);
                contender.cost = Weighing::of(points).cost(&measured, canonical);
                contender.points = measured.clone();
                contender.confirmed = measured;
                contender.standing = ContenderStanding::Measured {
                    against: served,
                    evidence,
                };
                // A trail is recorded when the challengers are ranked
                // again, as this piece ends; an unresolved lead stays
                // as it is.
                if evidence.verdict(rate) != Some(Verdict::Leads) {
                    return Ok(false);
                }
            }
        }
    }
    let key = |working| keying.key(implementation, working, &leading);
    let mut scope = ScopeQualification {
        deadline,
        source,
        points: point_states,
        indices: untimed,
        validator: &ground.validator,
        covered,
        default: ground.reference_artifact(),
        key: &key,
        building_seconds: 0.,
        validating_seconds: 0.,
        reference_seconds: 0.,
    };
    let covered = scope.qualify(&kernel);
    time.building_seconds += scope.building_seconds;
    time.validating_seconds += scope.validating_seconds;
    time.scope_validation_seconds +=
        (scope.validating_seconds - scope.reference_seconds).max(0.0);
    if let Err(exclusion) = covered {
        let exclusion = match exclusion {
            WorkError::Expired => return Err(WorkError::Expired),
            WorkError::Failed(exclusion) => exclusion,
        };
        ledger.failed += 1;
        ledger.reject(&leader, exclusion);
        return Ok(false);
    }
    // Serving prepares the chosen kernel as formed here. The unit's
    // handoff is its one served choice: the leader's replaces the
    // choice's it supersedes, which serving will never take.
    deadline.check(Duration::ZERO)?;
    kernel
        .hand_off_replacing(ledger.kernel(&ledger.incumbent).map(AsRef::as_ref))
        .map_err(|error| TuneError::Handoff(error.to_string()))?;
    // The choice it supersedes still holds its kernel in `ledger.kernels`
    // until the piece ends (`Ledger::release`).
    ledger.promote(leader);
    Ok(true)
}

/// What every result of one unit records about it.
struct Unit {
    tuning_identity: String,
    entry: String,
    backend: String,
    requirement: NumericalRequirement,
    implementation_identity: String,
    parameters: Vec<DeclaredParameter>,
}

impl Unit {
    /// The unit's record of `configurations`, choosing `overall`, its
    /// formed defaults' launches `default_launches`
    /// ([`NativePrepared::launch_programs`]).
    fn result(
        &self,
        configurations: Records,
        overall: &NativeSpecialization,
        method: TuningMethod,
        time: TuningTime,
        default_launches: Vec<Option<seismic_native_target::LaunchProgram>>,
    ) -> TuningResult {
        TuningResult {
            disposition: TuningDisposition::QualifiedCandidate,
            tuning_identity: self.tuning_identity.clone(),
            entry: self.entry.clone(),
            backend: self.backend.clone(),
            points: configurations.points,
            requirement: self.requirement.clone(),
            observations: configurations.observations,
            served: configurations.served,
            reselection: None,
            implementation_identity: self.implementation_identity.clone(),
            parameters: self.parameters.clone(),
            configurations: configurations.records,
            overall: Configuration::of(overall),
            method,
            time,
            coverage: None,
            default_launches,
        }
    }

    /// The canonical defaults as the served choice of a unit not yet
    /// searching, measured at `defaults`, the points discovered so far:
    /// none for a unit whose mandatory work alone is done. The unmeasured
    /// scope is explicit in what the record lacks.
    fn census(
        &self,
        records: Vec<PointRecord>,
        default: &NativeSpecialization,
        fell_back_to_reference: bool,
        ground: &Ground,
        defaults: Vec<PointMeasurement>,
        time: TuningTime,
    ) -> TuningResult {
        let kernel = &ground.kernel;
        let launches = kernel.launch_programs();
        // The canonical default is the reference itself: measuring it
        // qualifies nothing.
        let configurations = if defaults.is_empty() {
            Vec::new()
        } else {
            vec![ConfigurationRecord {
                formation: None,
                launches: launches.clone(),
                configuration: Configuration::of(default),
                artifact: Some(kernel.artifact().0.clone()),
                observations: Vec::new(),
                outcome: Outcome::Measured {
                    points: defaults,
                    confirmed: Vec::new(),
                },
            }]
        };
        let mut result = self.result(
            Records {
                points: records,
                records: configurations,
                served: vec![Configuration::of(default)],
                observations: ground.validator.observations(),
            },
            default,
            TuningMethod::Census,
            time,
            launches,
        );
        result.disposition =
            fallback_disposition(fell_back_to_reference, kernel.artifact().0.clone());
        result
    }
}

fn fallback_disposition(fell_back_to_reference: bool, artifact: String) -> TuningDisposition {
    if fell_back_to_reference {
        TuningDisposition::ReferenceFallback { artifact }
    } else {
        TuningDisposition::CanonicalFallback { artifact }
    }
}

/// The entry-wide parameters of `implementation`, as recorded.
pub(crate) fn entry_parameters(implementation: &NativeImplementation) -> Vec<DeclaredParameter> {
    implementation
        .params
        .iter()
        .map(|parameter| DeclaredParameter {
            name: parameter.name.clone(),
            launch: None,
            arithmetic: parameter.arithmetic,
            form: parameter.form,
            values: parameter.values.clone(),
        })
        .collect()
}

/// Derive `(sweep_chunk, sweep_ahead)` directly from the host's compile
/// worker parallelism (`workers.max(1)` and `2 * workers.max(1)`) instead of
/// hardcoded `16` / `48`.
fn sweep_window(workers: usize) -> (usize, usize) {
    let chunk = workers.max(1);
    (chunk, chunk.saturating_mul(2))
}

fn default_sweep_window() -> (usize, usize) {
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
    sweep_window(workers)
}

#[cfg(test)]
mod m17_sweep_window_tests {
    use super::*;

    #[test]
    fn sweep_window_scales_with_worker_count() {
        assert_eq!(sweep_window(0), (1, 2));
        assert_eq!(sweep_window(8), (8, 16));
        assert_eq!(sweep_window(32), (32, 64));
    }
}

/// The programs a search has formed and holds for the challengers it is
/// about to measure, as its unit's implementation is formed.
enum Programs {
    Launches(LaunchPrograms),
    Whole(WholePrograms),
}

/// The programs formed whole. Those of challengers not yet measured are
/// `ready`: each is taken by the piece that measures it, and the ledger
/// then holds its kernel only while it serves or leads
/// ([`Ledger::release`]). Its programs stay `held` apart from the kernel,
/// as launch programs do ([`LaunchPrograms`]), so a configuration converted
/// after its kernel was given up is assembled from them and compiles
/// nothing.
#[derive(Default)]
struct WholePrograms {
    ready: BTreeMap<Configuration, Result<Arc<NativePrepared>, Exclusion>>,
    held: BTreeMap<Configuration, HeldPrograms>,
    /// Programs formed so far.
    formed: usize,
    /// The canonical program, formed by grounding and held by the unit's
    /// ground for its life ([`Programs::grounded`]): its configuration and
    /// kernel.
    canonical: Option<(Configuration, Arc<NativePrepared>)>,
}

impl WholePrograms {
    /// The canonical program's kernel, where `configuration` is its.
    fn canonical_kernel(&self, configuration: &Configuration) -> Option<&Arc<NativePrepared>> {
        self.canonical
            .as_ref()
            .filter(|(canonical, _)| canonical == configuration)
            .map(|(_, kernel)| kernel)
    }
}

impl Programs {
    /// No programs yet of an implementation formed by launch
    /// (`launch_scoped`) or whole.
    fn of(launch_scoped: bool) -> Self {
        if launch_scoped {
            Self::Launches(LaunchPrograms::default())
        } else {
            Self::Whole(WholePrograms::default())
        }
    }

    /// The canonical program, `default` of `implementation`, was formed as
    /// `kernel`: its programs are formed, and held for the unit's life by
    /// its ground ([`Ground`]), so no challenger forms them again and giving
    /// up the held programs gives none of them up.
    fn grounded(
        &mut self,
        implementation: &OnDevice,
        default: &NativeSpecialization,
        kernel: &Arc<NativePrepared>,
    ) {
        match self {
            Self::Launches(programs) => {
                for (ordinal, variants) in launch_variants(implementation, std::slice::from_ref(default)) {
                    for variant in variants {
                        programs.formed.insert((ordinal, variant.clone()));
                        programs.canonical.insert((ordinal, variant));
                    }
                }
            }
            Self::Whole(programs) => {
                programs.canonical = Some((Configuration::of(default), kernel.clone()));
                programs.formed += 1;
            }
        }
    }

    /// The formation calls forming `specializations` makes: per launch
    /// whose held program lacks a variant they run, one compile of its
    /// source that also forms what `ahead` runs
    /// ([`LaunchPrograms::sources`]); or the program of each of them not
    /// formed yet, the canonical program never among them, and nothing of
    /// `ahead`, whose programs share no compile with theirs. None when
    /// everything is held.
    fn formables(
        &self,
        implementation: &OnDevice,
        specializations: &[NativeSpecialization],
        ahead: &[NativeSpecialization],
    ) -> Vec<Formable> {
        match self {
            Self::Launches(programs) => {
                let sources = programs.sources(implementation, specializations, ahead);
                if sources.is_empty() {
                    Vec::new()
                } else {
                    vec![Formable::Launches(sources)]
                }
            }
            Self::Whole(programs) => specializations
                .iter()
                .filter(|specialization| {
                    let configuration = Configuration::of(specialization);
                    !programs.ready.contains_key(&configuration) && programs.canonical_kernel(&configuration).is_none()
                })
                .cloned()
                .map(Formable::Program)
                .collect(),
        }
    }

    /// Hold the programs of a compile that ran, each call observed in the
    /// class it was priced by. Returns what the compile took.
    fn hold(&mut self, formed: Formed, price: &mut FormationPrice) -> Result<Duration, TuneError> {
        let programs = formed
            .calls
            .iter()
            .map(|call| call.formable.programs())
            .sum::<usize>();
        if programs > 0 {
            price
                .program_bytes
                .observe(formed.added_bytes / programs as f64);
        }
        for call in formed.calls {
            price.observe(call.class, call.elapsed);
            price.calls.push((
                call.formable.clone(),
                FormationRecord {
                    seconds: call.elapsed.as_secs_f64(),
                    programs: call.formable.programs(),
                    reused: call.class.0 == FormationClass::Kept,
                },
            ));
            match (&mut *self, call.formable, call.product) {
                (
                    Self::Launches(programs),
                    Formable::Launches(sources),
                    Product::Launches(held),
                ) => programs.hold(sources, held)?,
                (
                    Self::Whole(programs),
                    Formable::Program(specialization),
                    Product::Program(kernel),
                ) => {
                    let configuration = Configuration::of(&specialization);
                    // Assembled again from its held programs, it was formed
                    // before.
                    if !programs.held.contains_key(&configuration) {
                        programs.formed += 1;
                    }
                    programs.ready.insert(configuration, kernel);
                }
                _ => unreachable!("a unit's compile forms what its programs asked for"),
            }
        }
        Ok(formed.elapsed)
    }

    /// How each of `specializations`, formed for the piece about to
    /// measure them, was formed: the formation calls made since the last
    /// piece's ([`FormationPrice::calls`]), which this takes. Launch
    /// variants of a piece's challengers are formed by the same calls, so
    /// each challenger states all of them; a whole program states its own
    /// call. One for which no call was made ran held programs.
    fn records(
        &self,
        price: &mut FormationPrice,
        specializations: &[NativeSpecialization],
    ) -> Vec<FormationRecord> {
        let calls = std::mem::take(&mut price.calls);
        let held = FormationRecord {
            seconds: 0.,
            programs: 0,
            reused: true,
        };
        specializations
            .iter()
            .map(|specialization| {
                calls
                    .iter()
                    .filter(|(formable, _)| match (self, formable) {
                        (Self::Launches(_), _) => true,
                        (Self::Whole(_), Formable::Program(formed)) => formed == specialization,
                        (Self::Whole(_), Formable::Launches(_)) => false,
                    })
                    .fold(held, |sum, (_, call)| FormationRecord {
                        seconds: sum.seconds + call.seconds,
                        programs: sum.programs + call.programs,
                        reused: sum.reused && call.reused,
                    })
            })
            .collect()
    }

    /// Form `specializations`: first, in one compile, whatever of them is
    /// not held ([`Programs::formables`]); then each of them from what is
    /// held.
    fn form(
        &mut self,
        formation: &Formation<'_>,
        specializations: &[NativeSpecialization],
        ahead: &[NativeSpecialization],
    ) -> Result<Vec<Result<Arc<NativePrepared>, Exclusion>>, TuneError> {
        let implementation = formation.implementation;
        if let Some(forming) =
            formation.forming(self.formables(implementation, specializations, ahead))
        {
            self.hold(
                forming.run(),
                &mut formation.price.lock().expect("formation price lock"),
            )?;
        }
        Ok(specializations
            .iter()
            .map(|specialization| match self {
                // Assembled from the held launch programs: nothing compiles.
                Self::Launches(_) => NativePrepared::prepare_implementation(
                    formation.charges.device(),
                    formation.module,
                    formation.entry,
                    formation.logical,
                    formation.bindings.clone(),
                    specialization.clone(),
                    formation.cpu,
                    implementation.implementation().clone(),
                )
                .map_err(|error| Exclusion::Formation(prepare_message(error)))
                .and_then(|kernel| serving(kernel, formation.served)),
                Self::Whole(programs) => {
                    let configuration = Configuration::of(specialization);
                    // The canonical program is its ground's, held for the
                    // unit's life.
                    if let Some(kernel) = programs.canonical_kernel(&configuration) {
                        return Ok(kernel.clone());
                    }
                    let kernel = programs
                        .ready
                        .remove(&configuration)
                        .expect("the program was formed above or ahead");
                    if let Ok(kernel) = &kernel {
                        programs.held.insert(configuration, kernel.programs());
                    }
                    kernel
                }
            })
            .collect())
    }

    /// How many programs are held: launch variants, or whole programs.
    fn holding(&self) -> usize {
        match self {
            Self::Launches(programs) => programs.holding(),
            Self::Whole(programs) => programs.held.len() + programs.ready.len(),
        }
    }

    /// Programs formed so far, each once: launch variants, or whole
    /// programs, the canonical program's among them.
    fn formed(&self) -> usize {
        match self {
            Self::Launches(programs) => programs.formed.len(),
            Self::Whole(programs) => programs.formed,
        }
    }

    /// Give up every held program: the unit has no work left for them, or
    /// its consumer needs their bytes. What was formed stays counted.
    fn clear(&mut self) {
        match self {
            Self::Launches(programs) => programs.held.clear(),
            Self::Whole(programs) => {
                programs.ready.clear();
                programs.held.clear();
            }
        }
    }
}

/// The launch programs a search holds for the configurations it is about
/// to measure. A launch's variants share one source, so those about to be
/// measured are formed in one compile and the configurations assembled
/// from them form nothing; a variant is formed only when a configuration
/// about to be measured runs it.
///
/// What was formed stays held for as long as the unit has work and its
/// consumer has room for it: every compile call's programs are kept beside
/// the earlier ones, so a variant is formed once however often a
/// configuration that runs it is measured, compared again or converted. A
/// unit gives its programs up only when its consumer asks, for the bytes
/// ([`UnitSearch::give_up_programs`]), or has no work left; a variant given
/// up is formed again when a configuration that runs it is measured again.
/// Releasing by role instead (keeping only what was about to be measured)
/// made a compile call in 861 of one load's 873 measuring pieces where
/// holding made one in 172 of 848, and took 40 s of compiles for 21 s.
#[derive(Default)]
struct LaunchPrograms {
    /// Per launch, each compile call's variants and the programs that hold
    /// them.
    held: BTreeMap<usize, Vec<(BTreeSet<plan::LaunchVariant>, Rc<HeldPrograms>)>>,
    /// Every launch variant formed so far.
    formed: BTreeSet<(usize, plan::LaunchVariant)>,
    /// The canonical program's launch variants: held by its kernel for the
    /// unit's life, never given up with the rest ([`Programs::grounded`]).
    canonical: BTreeSet<(usize, plan::LaunchVariant)>,
}

/// By launch, the variants `specializations` of `implementation` run: a
/// configuration runs only the launches it reaches
/// ([`NativeImplementation::reachable`]), as preparation forms it.
fn launch_variants(
    implementation: &OnDevice,
    specializations: &[NativeSpecialization],
) -> BTreeMap<usize, BTreeSet<plan::LaunchVariant>> {
    let mut variants = BTreeMap::<usize, BTreeSet<plan::LaunchVariant>>::new();
    for specialization in specializations {
        let specialization = implementation.with_owned_defaults(specialization.clone());
        for ordinal in 0..implementation.launches.len() {
            if !implementation.reachable(&specialization, ordinal) {
                continue;
            }
            variants
                .entry(ordinal)
                .or_default()
                .insert(plan::LaunchVariant {
                    code: plan::code_values(implementation, &specialization, ordinal),
                    group_size: implementation.static_group_size(&specialization, ordinal),
                });
        }
    }
    variants
}

impl LaunchPrograms {
    /// Whether a held program of launch `ordinal`, or the canonical
    /// program, has `variant`.
    fn holds(&self, ordinal: usize, variant: &plan::LaunchVariant) -> bool {
        self.canonical.contains(&(ordinal, variant.clone()))
            || self
                .held
                .get(&ordinal)
                .is_some_and(|held| held.iter().any(|(variants, _)| variants.contains(variant)))
    }

    /// The launch sources forming `specializations` compiles: per launch
    /// with a variant they run that no held program has, those variants
    /// and the variants `ahead` (the configurations measured next) run of
    /// that launch that none has either. A compile call has a cost of its
    /// own besides what each variant it forms costs, so a call that must
    /// happen also forms what is measured next. None when every variant is
    /// held ([`launch_variants`]): a launch a configuration does not reach
    /// is formed for it in no variant.
    fn sources(
        &self,
        implementation: &OnDevice,
        specializations: &[NativeSpecialization],
        ahead: &[NativeSpecialization],
    ) -> Vec<plan::LaunchSource> {
        let mut next = launch_variants(implementation, ahead);
        launch_variants(implementation, specializations)
            .into_iter()
            .filter_map(|(ordinal, mut variants)| {
                variants.retain(|variant| !self.holds(ordinal, variant));
                if variants.is_empty() {
                    return None;
                }
                variants.extend(
                    next.remove(&ordinal)
                        .unwrap_or_default()
                        .into_iter()
                        .filter(|variant| !self.holds(ordinal, variant)),
                );
                Some(plan::LaunchSource {
                    ordinal,
                    variants: variants.into_iter().collect(),
                })
            })
            .collect()
    }

    /// How many launch variants the held programs have.
    fn holding(&self) -> usize {
        self.held
            .values()
            .flatten()
            .map(|(variants, _)| variants.len())
            .sum()
    }

    /// Hold the programs `held` of a compile of `sources` that ran.
    fn hold(
        &mut self,
        sources: Vec<plan::LaunchSource>,
        held: Result<HeldPrograms, String>,
    ) -> Result<(), TuneError> {
        let held =
            Rc::new(held.map_err(|error| TuneError::DefaultUnusable(Exclusion::Formation(error)))?);
        for source in sources {
            self.formed.extend(
                source
                    .variants
                    .iter()
                    .cloned()
                    .map(|variant| (source.ordinal, variant)),
            );
            self.held
                .entry(source.ordinal)
                .or_default()
                .push((source.variants.into_iter().collect(), held.clone()));
        }
        Ok(())
    }
}

/// One boundary assignment as the sweeps left it: its score, its values
/// and each group's best assignment under it. A boundary no sweep reached
/// stands at its base: the seed's group assignments under it.
type Boundary = (f64, Vec<u64>, Vec<Vec<u64>>);

/// The nearby admissible change of each coordinate of `group` from its
/// assignment in `base`, in each direction: the nearest declared value the
/// domain admits there, with the other coordinates as `base` has them
/// wherever it permits ([`plan::Domain::nearest`]). Coupled restrictions
/// can require more than one coordinate to change; those are still real
/// starts.
fn coordinate_starts(
    domain: &dyn plan::Domain,
    group: &plan::Group,
    base: &NativeSpecialization,
) -> Result<Vec<NativeSpecialization>, TuneError> {
    let seed = group.assignment(base);
    let mut starts = Vec::<NativeSpecialization>::new();
    for coordinate in 0..group.parameters.len() {
        for ladder in group.steps(&seed, coordinate) {
            for assignment in ladder {
                // The moved coordinate alone is held: the others give way
                // where a restriction couples them to it.
                let admitted = domain
                    .nearest(
                        base,
                        &group.parameters[coordinate..=coordinate],
                        &assignment[coordinate..=coordinate],
                    )
                    .map_err(planning)?;
                if let Some(start) = admitted {
                    if !starts.contains(&start) {
                        starts.push(start);
                    }
                    break;
                }
            }
        }
    }
    Ok(starts)
}

/// Give each group one nearby change before giving any group its second.
/// Declaration order cannot let a large first group consume the complete
/// search slice before later launches have a rival.
fn coverage_order(
    domain: &dyn plan::Domain,
    groups: &[plan::Group],
    base: &NativeSpecialization,
) -> Result<Vec<NativeSpecialization>, TuneError> {
    let starts = groups
        .iter()
        .map(|group| coordinate_starts(domain, group, base))
        .collect::<Result<Vec<_>, _>>()?;
    Ok((0..starts.iter().map(Vec::len).max().unwrap_or(0))
        .flat_map(|round| {
            starts
                .iter()
                .filter_map(move |starts| starts.get(round).cloned())
        })
        .collect())
}

/// One group's sweep under one base, as far as planning has taken it. A
/// sweep asks its group's domain in one order; planning continues it from
/// here each time, so its work follows what was measured since, never
/// everything measured before.
struct Sweep {
    /// The group's assignment under the base: where the sweep starts.
    seed: Vec<u64>,
    /// Every assignment asked for so far, the seed among them. An
    /// assignment's place in the order asked is how many were asked before
    /// it.
    asked: BTreeSet<Vec<u64>>,
    /// Asked for and not yet measured, in the order asked: each one's
    /// place in that order, and its configuration.
    pending: Vec<(usize, Configuration, NativeSpecialization)>,
    /// How many of the group's form starts were asked for.
    starts: usize,
    /// Each form's leader: the cheapest measured assignment of that form,
    /// the first asked among equals, with its cost and its place in the
    /// order asked.
    leaders: BTreeMap<Vec<u64>, (Vec<u64>, f64, usize)>,
    /// The leaders whose neighbours a round took up.
    expanded: BTreeSet<Vec<u64>>,
    /// The round in progress: enough awaited measurement before all its
    /// leaders' neighbours were asked for.
    round: Option<Round>,
    /// The group's choice under the base: the cheapest measured
    /// assignment, the seed's own among equals, so an unobserved group
    /// keeps it.
    best: (Vec<u64>, f64),
    /// Every measured assignment ranked in this sweep (`(sequence,
    /// assignment, configuration)`), starting with the seed at `0`, so
    /// objective reweighting can rebuild `leaders` and `best` from retained
    /// measurements without re-asking the domain.
    ranked: Vec<(usize, Vec<u64>, Configuration)>,
    /// Next sequence ordinal assigned to a newly asked assignment.
    sequence: usize,
    /// What the leaders' neighbourhoods do not reach, walked from what the
    /// domain admits as it is asked for ([`RestWalk`]) from the seed over
    /// coordinates that are not inert, initialized when the walk begins, and
    /// whether all of it was asked for: the group's active admissible
    /// assignments are then all measured, passed over as inert, or awaiting
    /// measurement.
    rest: Option<RestWalk>,
    exhausted: bool,
    /// What awaits measurement was asked for from the rest, not by a
    /// leader's round.
    resting: bool,
}

/// The order in which a search asks for what its leaders' neighbourhoods
/// did not reach: the one place that order is decided, walked lazily and
/// never listed whole, since a group's admissible assignments can number
/// the product of its parameters' values (16 values of each of 12
/// parameters is 2.8e14). From where a sweep started, it yields every
/// other admissible assignment once, and nothing else of the search reads
/// how: a policy that orders them otherwise replaces this alone.
///
/// The order is the declared one nearest the start first: the assignments
/// that change one coordinate, then two, and so on; within a number, the
/// sets of changed coordinates in lexicographic order ([`plan::Subsets`],
/// the order [`plan::TuningPartition::nearest`] looks in); within a set, by
/// the position of each changed coordinate's value in its declared values,
/// the coordinates in order. Each set is asked of the domain alone, every
/// other coordinate held at the start and every coordinate of the set
/// changed from it ([`plan::Domain::admissible`]), a batch at a time
/// resuming after the last assignment yielded: the domain's walk yields
/// exactly this order, so nothing is sorted. The work of a batch is the
/// declared assignments between the resume point and the batch's last item
/// that no prefix of the declaration's `where` excludes, so it follows what
/// the `where` leaves open: a `where` that decides no prefix (`A + B + C +
/// D == 4`) walks them all to yield one item or none, and a walk to
/// exhaustion reads at most the group's declared product, as listing it
/// whole did. A set the domain admits nothing of costs the walk of what is
/// undecided in it, there are at most 2^movable sets, and which are empty
/// is known only by asking. A V4.1 attention_decode declaration names
/// 129,024 assignments of which 28 are admissible.
struct RestWalk {
    /// The coordinates the start has other declared values of.
    movable: Vec<usize>,
    /// The sets of places in `movable` changed, nearest first, as nearest
    /// configurations are looked for ([`plan::Subsets`]).
    sets: plan::Subsets,
    /// The coordinates the set being walked changes.
    changing: Vec<usize>,
    /// The values of the set's coordinates in the last assignment the
    /// domain gave of it: where its next batch resumes; none before its
    /// first.
    last: Option<Vec<u64>>,
    /// The domain has given every assignment of the set, or no set is
    /// begun.
    done: bool,
    /// The set's assignments the domain gave and the walk has not yet
    /// yielded, in order.
    queue: std::collections::VecDeque<Vec<u64>>,
}

impl RestWalk {
    #[cfg(test)]
    fn new(values: &[Vec<u64>], start: &[u64]) -> Self {
        let movable = (0..start.len())
            .filter(|&coordinate| values[coordinate].iter().any(|value| *value != start[coordinate]))
            .collect::<Vec<_>>();
        Self::over(movable)
    }

    fn over(movable: Vec<usize>) -> Self {
        Self {
            sets: plan::Subsets::nearest_first(movable.len()),
            movable,
            changing: Vec::new(),
            last: None,
            done: true,
            queue: std::collections::VecDeque::new(),
        }
    }

    /// Begin the next set of changed coordinates; false after the last.
    fn advance(&mut self) -> bool {
        let Some(places) = self.sets.next() else {
            return false;
        };
        self.changing = places.into_iter().map(|place| self.movable[place]).collect();
        self.last = None;
        self.done = false;
        true
    }

    /// The next admissible assignment of the rest: `at_start` is the base
    /// with the group at `start`, `domain` what admits, and `batch` how
    /// many assignments to ask the domain for at once (at least one).
    fn next(
        &mut self,
        domain: &dyn plan::Domain,
        group: &plan::Group,
        at_start: &NativeSpecialization,
        start: &[u64],
        batch: usize,
    ) -> Result<Option<Vec<u64>>, plan::PlanError> {
        assert!(batch > 0, "the rest is asked for a batch at a time");
        loop {
            if let Some(assignment) = self.queue.pop_front() {
                return Ok(Some(assignment));
            }
            if self.done && !self.advance() {
                return Ok(None);
            }
            let parameters = self
                .changing
                .iter()
                .map(|&coordinate| group.parameters[coordinate].clone())
                .collect::<Vec<_>>();
            let given = domain.admissible(at_start, &parameters, self.last.as_deref(), batch)?;
            self.done = given.len() < batch;
            if let Some(last) = given.last() {
                self.last = Some(last.clone());
            }
            for values in given {
                let mut assignment = start.to_vec();
                for (&coordinate, value) in self.changing.iter().zip(values) {
                    assignment[coordinate] = value;
                }
                self.queue.push_back(assignment);
            }
        }
    }
}

/// A round of a sweep: its leaders, the cheapest form's first, and the
/// next step from the leader in turn to ask for.
struct Round {
    leaders: Vec<Vec<u64>>,
    leader: usize,
    neighbour: usize,
}

/// What a sweep asks a leader for: a form one form parameter from the
/// leader's (the coordinate and its value), or an assignment of the
/// leader's form one other parameter from it.
enum Step {
    Form((usize, u64)),
    Neighbour(Vec<u64>),
}

impl Sweep {
    /// A sweep of `group` from `seed` (at `base`), which costs `cost`.
    fn new(group: &plan::Group, seed: Vec<u64>, base: Configuration, cost: f64) -> Self {
        Self {
            asked: BTreeSet::from([seed.clone()]),
            pending: Vec::new(),
            starts: 0,
            leaders: BTreeMap::from([(group.form(&seed), (seed.clone(), cost, 0))]),
            expanded: BTreeSet::new(),
            round: None,
            best: (seed.clone(), cost),
            ranked: vec![(0, seed.clone(), base)],
            sequence: 1,
            rest: None,
            exhausted: false,
            resting: false,
            seed,
        }
    }

    /// `assignment`, asked for `sequence`th at `configuration`, measured at `cost`.
    fn rank(
        &mut self,
        group: &plan::Group,
        assignment: Vec<u64>,
        configuration: Configuration,
        cost: f64,
        sequence: usize,
    ) {
        self.ranked
            .push((sequence, assignment.clone(), configuration));
        self.record_rank(group, assignment, cost, sequence);
    }

    fn record_rank(
        &mut self,
        group: &plan::Group,
        assignment: Vec<u64>,
        cost: f64,
        sequence: usize,
    ) {
        let leader = self
            .leaders
            .entry(group.form(&assignment))
            .or_insert_with(|| (assignment.clone(), cost, sequence));
        if cost
            .total_cmp(&leader.1)
            .then_with(|| sequence.cmp(&leader.2))
            .is_lt()
        {
            *leader = (assignment.clone(), cost, sequence);
        }
        let seed = &self.seed;
        if cost
            .total_cmp(&self.best.1)
            .then_with(|| (assignment != *seed).cmp(&(self.best.0 != *seed)))
            .then_with(|| assignment.cmp(&self.best.0))
            .is_lt()
        {
            self.best = (assignment, cost);
        }
    }

    /// Rebuild `leaders` and `best` from retained measurements under `weighing`.
    fn rerank(
        &mut self,
        swept: &HashMap<Configuration, Option<Vec<PointMeasurement>>>,
        reference: &[PointMeasurement],
        seed_cfg: &Configuration,
        group: &plan::Group,
        weighing: &Weighing,
    ) {
        let cost_of = |configuration: &Configuration| {
            let measured = if configuration == seed_cfg {
                reference
            } else {
                swept
                    .get(configuration)
                    .and_then(Option::as_deref)
                    .expect("sweep measurement is retained")
            };
            weighing.cost(measured, reference).total()
        };
        let base_cost = cost_of(&self.ranked[0].2);
        self.leaders.clear();
        self.leaders
            .insert(group.form(&self.seed), (self.seed.clone(), base_cost, 0));
        self.best = (self.seed.clone(), base_cost);
        for index in 1..self.ranked.len() {
            let (sequence, assignment, configuration) = &self.ranked[index];
            let cost = cost_of(configuration);
            let assignment = assignment.clone();
            let sequence = *sequence;
            self.record_rank(group, assignment, cost, sequence);
        }
    }
}

/// The search of one unit's planned domain, as far as it got: the one
/// order in which a search asks its domain for configurations, whichever
/// way the unit's programs are formed and whoever measures them. It forms
/// and measures nothing itself: [`GroupSearch::plan`] names the next
/// challengers from everything recorded so far, and whoever measures them
/// says what they measured ([`GroupSearch::record`]). A unit's search
/// measures on its device ([`Run`]); a replay answers from a survey's
/// record ([`super::replay`]).
pub struct GroupSearch {
    partition: Rc<plan::TuningPartition>,
    /// Whole combinations the sweeps' group choices generate, each measured
    /// as a configuration of its own before it can lead.
    pending: BTreeMap<Configuration, NativeSpecialization>,
    /// The reference of every cost: the defaults.
    seed: NativeSpecialization,
    reference: Vec<PointMeasurement>,
    /// The consumer's hints ([`UnitPlan::start`]).
    start: Vec<ParameterValues>,
    /// Every configuration measured, with its measurement; none for one
    /// that could not be formed or measured. Planning names only what is
    /// missing of these.
    swept: HashMap<Configuration, Option<Vec<PointMeasurement>>>,
    /// Each group's sweep under each base, by the base's boundary and the
    /// group, as far as planning has taken it.
    sweeps: BTreeMap<(Vec<u64>, usize), Sweep>,
    /// Requests the sweeps have made of the declared domain: one for each
    /// assignment asked for, admitted or not.
    requests: usize,
    default_boundary: Vec<u64>,
    /// The timed points' weights in the objective.
    weights: Vec<f64>,
    /// Every configuration the search has asked its domain for, measured
    /// or not: the declared domain is never produced, and this is all of
    /// it that exists.
    generated: BTreeSet<Configuration>,
    /// The last planning went through its whole order and named nothing:
    /// the one way a search ends ([`GroupSearch::exhausted`]).
    ended: bool,
    /// The piece planned last measures other forms' representatives: the
    /// unit's structural exploration, ahead of every refinement.
    structural: bool,
    /// The piece the planning in progress names: the first work its pass
    /// finds missing.
    proposed: Option<Piece>,
    /// Passes of the sweeps so far: whose turn it is to ask for the rest of
    /// its group ([`RestWalk`]).
    rest_turn: usize,
}

impl GroupSearch {
    /// Open the search of `partition` from `seed`, the defaults, measured
    /// at `reference` (keyed as every later measurement is) at timed points
    /// that weigh `weights` in the objective, with the consumer's hints
    /// `start`. Nothing is asked of the domain here.
    pub fn new(
        partition: plan::TuningPartition,
        seed: NativeSpecialization,
        reference: Vec<PointMeasurement>,
        weights: Vec<f64>,
        start: Vec<ParameterValues>,
    ) -> Self {
        Self {
            default_boundary: partition.boundary_of(&seed),
            partition: Rc::new(partition),
            pending: BTreeMap::new(),
            seed,
            reference,
            start,
            swept: HashMap::new(),
            sweeps: BTreeMap::new(),
            requests: 0,
            weights,
            generated: BTreeSet::new(),
            ended: false,
            structural: false,
            proposed: None,
            rest_turn: 0,
        }
    }

    /// How many configurations the declaration's value lists name: the
    /// product of every parameter's values, which `where` can only reduce.
    /// A number alone: nothing is produced to count it.
    pub fn declared(&self) -> u128 {
        let boundary = self
            .partition
            .boundary_values
            .iter()
            .fold(1u128, |product, values| {
                product.saturating_mul(values.len() as u128)
            });
        self.partition
            .groups
            .iter()
            .fold(boundary, |product, group| {
                product.saturating_mul(group.declared())
            })
    }

    /// Whether the search has asked for everything its order reaches and
    /// measured it: every sweep begun has asked for all its group declares,
    /// and nothing asked for awaits measurement. The sweeps are those of
    /// the groups under every boundary that was a base: the boundaries one
    /// parameter from each base that led.
    ///
    /// This is exactly when [`GroupSearch::plan`] names nothing: planning
    /// that names no piece has gone through its whole order, every form,
    /// base and coverage of the present leader measured and every sweep at
    /// its end, and planning that has anything left names it. A search
    /// that stopped any other way is not exhausted.
    pub fn exhausted(&self) -> bool {
        self.ended
    }

    /// Whether what a sweep has awaiting measurement is of the rest of its
    /// group: every leader's neighbourhood under that sweep is measured.
    pub fn resting(&self) -> bool {
        self.sweeps
            .values()
            .any(|sweep| sweep.resting && !sweep.pending.is_empty())
    }

    /// `specialization` was measured at `measured`, or could not be formed
    /// or measured (none): planning asks for it no more.
    pub fn record(
        &mut self,
        specialization: &NativeSpecialization,
        measured: Option<Vec<PointMeasurement>>,
    ) {
        let configuration = Configuration::of(specialization);
        self.pending.remove(&configuration);
        self.swept.insert(configuration, measured);
    }

    /// Update objective weights, rebuilding active sweep leaders and best
    /// choices from retained measurements and discarding stale unmeasured
    /// sweep/combination queues so exploration follows the new objective.
    pub fn reweigh(&mut self, weights: Vec<f64>) -> bool {
        if self.weights == weights {
            return false;
        }
        let newly_weighted = self
            .weights
            .iter()
            .zip(&weights)
            .any(|(old, new)| *old <= 0. && *new > 0.);
        self.weights = weights;
        self.pending.clear();
        let weighing = Weighing {
            weights: self.weights.clone(),
        };
        let seed_cfg = Configuration::of(&self.seed);
        let mut reopened = false;
        for ((_, group_index), sweep) in &mut self.sweeps {
            let group = &self.partition.groups[*group_index];
            let had_pending = !sweep.pending.is_empty();
            for (_, _, specialization) in sweep.pending.drain(..) {
                sweep.asked.remove(&group.assignment(&specialization));
            }
            if had_pending || newly_weighted {
                let was_resting = sweep.resting;
                sweep.starts = 0;
                sweep.expanded.clear();
                sweep.round = None;
                sweep.resting = false;
                if was_resting || (had_pending && sweep.rest.is_some()) || newly_weighted {
                    sweep.rest = None;
                }
                sweep.exhausted = false;
                reopened = true;
            }
            sweep.rerank(&self.swept, &self.reference, &seed_cfg, group, &weighing);
            if !sweep.exhausted
                && sweep
                    .leaders
                    .values()
                    .any(|(leader, _, _)| !sweep.expanded.contains(leader))
            {
                reopened = true;
            }
        }
        if reopened || newly_weighted {
            self.ended = false;
        }
        true
    }

    /// The one rule for what is not worth forming: a change of `base`,
    /// measured at `baseline`, that under the same boundary is expected to
    /// run the work `base` runs at every point with serving demand
    /// ([`plan::Domain::forecast`]). It cannot change the service cost, so
    /// it has no expected improvement and nothing is formed or measured
    /// for it. A group none of whose launches works where there is demand
    /// is the case where this holds of every change of it. The served
    /// choice is still covered at the points without demand, by its
    /// conversion alone.
    fn inert(
        &self,
        domain: &dyn plan::Domain,
        candidate: &NativeSpecialization,
        base: &NativeSpecialization,
        baseline: &[PointMeasurement],
    ) -> bool {
        self.partition.boundary_of(candidate) == self.partition.boundary_of(base)
            && baseline
                .iter()
                .zip(&self.weights)
                .enumerate()
                .all(|(point, (measured, weight))| {
                    *weight <= 0.
                        || domain.forecast(point, &measured.key, candidate) == measured.key
                })
    }

    /// Whether moving `address` to `value` from `reference` (measured at
    /// `reference_baseline`) can change the forecasted work at any weighted
    /// point. Only admissible configurations are passed to `domain.forecast`.
    fn coordinate_active(
        &self,
        domain: &dyn plan::Domain,
        address: &plan::ParameterAddress,
        value: u64,
        reference: &NativeSpecialization,
        reference_baseline: &[PointMeasurement],
    ) -> Result<bool, TuneError> {
        let single = std::slice::from_ref(address);
        if let Some(placed) = domain.place(reference, single, &[value]).map_err(planning)? {
            return Ok(!self.inert(domain, &placed, reference, reference_baseline));
        }
        let Some(witness) = domain.nearest(reference, single, &[value]).map_err(planning)? else {
            return Ok(false);
        };
        let current = address.value(reference);
        if let Some(without) = domain.place(&witness, single, &[current]).map_err(planning)? {
            return Ok(
                self.partition.boundary_of(&witness) != self.partition.boundary_of(&without)
                    || reference_baseline.iter().zip(&self.weights).enumerate().any(
                        |(point, (measured, weight))| {
                            *weight > 0.
                                && domain.forecast(point, &measured.key, &witness)
                                    != domain.forecast(point, &measured.key, &without)
                        },
                    ),
            );
        }
        Ok(!self.inert(domain, &witness, reference, reference_baseline))
    }

    /// The coordinates of `group` that have another declared value from
    /// `seed` and are not inert at `base` or at any measured form leader of
    /// `sweep`. Coordinates inert at every measured form cannot change the
    /// service cost and are excluded from [`RestWalk`] so it never enumerates
    /// their Cartesian product.
    fn active_coordinates(
        &self,
        domain: &dyn plan::Domain,
        group: &plan::Group,
        base: &NativeSpecialization,
        baseline: &[PointMeasurement],
        seed: &[u64],
        leaders: &BTreeMap<Vec<u64>, (Vec<u64>, f64, usize)>,
    ) -> Result<Vec<usize>, TuneError> {
        let mut references = vec![(base.clone(), baseline)];
        for (leader, _, _) in leaders.values() {
            if leader == seed {
                continue;
            }
            if let Some(placed) = domain
                .place(base, &group.parameters, leader)
                .map_err(planning)?
            {
                if let Some(Some(measured)) = self.swept.get(&Configuration::of(&placed)) {
                    references.push((placed, measured.as_slice()));
                }
            }
        }
        let mut active = Vec::new();
        for coordinate in 0..seed.len() {
            let address = &group.parameters[coordinate];
            if !group.values[coordinate]
                .iter()
                .any(|&value| value != seed[coordinate])
            {
                continue;
            }
            let mut moves = false;
            'refs: for (reference, reference_baseline) in &references {
                let current = address.value(reference);
                for &value in &group.values[coordinate] {
                    if value != current
                        && self.coordinate_active(
                            domain,
                            address,
                            value,
                            reference,
                            reference_baseline,
                        )?
                    {
                        moves = true;
                        break 'refs;
                    }
                }
            }
            if moves {
                active.push(coordinate);
            }
        }
        Ok(active)
    }

    /// The consumer's hints the domain admits, as whole configurations:
    /// the defaults with the hinted values of the parameters the plan
    /// moves. A hint that moves a parameter the plan holds, or that the
    /// domain does not admit, is skipped.
    fn hints(&self, domain: &dyn plan::Domain) -> Result<Vec<NativeSpecialization>, TuneError> {
        let planned = self
            .partition
            .boundary
            .iter()
            .chain(
                self.partition
                    .groups
                    .iter()
                    .flat_map(|group| &group.parameters),
            )
            .collect::<Vec<_>>();
        let mut hints = Vec::new();
        for hint in &self.start {
            let mut moved = (Vec::new(), Vec::new());
            let held = hint.iter().all(|(name, value)| {
                let address = plan::ParameterAddress::Entry(name.clone());
                if planned.contains(&&address) {
                    moved.0.push(address);
                    moved.1.push(*value);
                    true
                } else {
                    self.seed.param(name) == Some(*value)
                }
            });
            if held {
                hints.extend(
                    domain
                        .place(&self.seed, &moved.0, &moved.1)
                        .map_err(planning)?,
                );
            }
        }
        Ok(hints)
    }

    /// The representative of the form that has the form parameter at
    /// `address` at `value`: the first of `hints` of that form, which its
    /// consumer named; else the configuration of the form nearest the
    /// defaults ([`plan::Domain::nearest`]), where a parameter the form
    /// needs moved has given way. None when the domain admits none.
    fn representative(
        &self,
        domain: &dyn plan::Domain,
        hints: &[NativeSpecialization],
        address: &plan::ParameterAddress,
        value: u64,
    ) -> Result<Option<NativeSpecialization>, TuneError> {
        match hints.iter().find(|hint| address.value(hint) == value) {
            Some(hint) => Ok(Some(hint.clone())),
            None => domain
                .nearest(&self.seed, std::slice::from_ref(address), &[value])
                .map_err(planning),
        }
    }

    /// Planning named its piece: the rest of its pass names nothing.
    fn named(&self) -> bool {
        self.proposed.is_some()
    }

    /// Add a whole configuration to the piece planning names, unless it
    /// named a sweep already.
    fn propose_whole(&mut self, configuration: &NativeSpecialization) {
        match &mut self.proposed {
            None => self.proposed = Some(Piece::Whole(vec![configuration.clone()])),
            Some(Piece::Whole(configurations)) => configurations.push(configuration.clone()),
            Some(_) => {}
        }
    }

    /// Name the candidates `ready` of `group` as the piece to measure
    /// together, unless planning named one already. The whole chunk is
    /// formed together: one compile per launch also forms the variants
    /// measured next (`ahead`), so a compile's fixed cost is paid once for
    /// many candidates.
    fn propose_sweep(
        &mut self,
        group: usize,
        baseline: &[PointMeasurement],
        ready: &[NativeSpecialization],
        ahead: &[NativeSpecialization],
    ) {
        if ready.is_empty() || self.named() {
            return;
        }
        self.proposed = Some(Piece::Sweep {
            group,
            baseline: baseline.to_vec(),
            ready: ready.to_vec(),
            ahead: ahead.to_vec(),
        });
    }
}

impl Run {
    /// Form the challengers of `piece` and measure and admit them at the
    /// timed points. The timed run compares at the timed points; untimed
    /// served points are a leader's coverage check alone.
    #[allow(clippy::too_many_arguments)]
    fn perform(
        &mut self,
        piece: Piece,
        programs: &mut Programs,
        formation: &Formation<'_>,
        points: &[PreparedPoint<'_>],
        settings: &SearchSettings,
        min_sample_seconds: f64,
        rates: &mut Rates,
        weighing: &Weighing,
        ledger: &mut Ledger,
        admission: &mut Admission,
        forming_seconds: &mut f64,
        measuring_seconds: &mut f64,
        deadline: Deadline,
    ) -> Result<(), WorkError<TuneError>> {
        deadline.check(Duration::ZERO)?;
        let implementation = formation.implementation;
        let (specializations, ahead, group) = match piece {
            Piece::Whole(configurations) => (configurations, Vec::new(), None),
            Piece::Sweep {
                group,
                baseline,
                ready,
                ahead,
            } => (ready, ahead, Some((group, baseline))),
        };
        let began = Instant::now();
        let formed = programs.form(formation, &specializations, &ahead)?;
        *forming_seconds += began.elapsed().as_secs_f64();
        let formations = programs.records(
            &mut formation.price.lock().expect("formation price lock"),
            &specializations,
        );
        let mut candidates = Vec::with_capacity(specializations.len());
        let mut candidate_formations = Vec::with_capacity(specializations.len());
        for ((specialization, formation), kernel) in
            specializations.into_iter().zip(formations).zip(formed)
        {
            match kernel {
                Ok(kernel) => {
                    candidates.push(Candidate {
                        specialization,
                        kernel,
                        evidence: Tally::default(),
                    });
                    candidate_formations.push(formation);
                }
                Err(exclusion) => {
                    self.search.record(&specialization, None);
                    ledger.exclude(
                        Configuration::of(&specialization),
                        Some(formation),
                        None,
                        exclusion,
                    );
                }
            }
        }
        let began = Instant::now();
        let keying = &self.keying;
        let key: Key<'_> =
            &|working, specialization| keying.key(implementation, working, specialization);
        // Every challenger of the piece is measured beside the served
        // choice in one session: a sweep's candidates where their group's
        // launches work, from the measurement of what they change; whole
        // configurations at every point, from the defaults'.
        let served = ledger.incumbent();
        let (served_kernel, served_points) = (
            ledger.incumbent_kernel().clone(),
            served.points.clone(),
        );
        let (affected, baseline) = match &group {
            Some((group, baseline)) => (
                Some(self.search.partition.groups[*group].launches.as_slice()),
                baseline.as_slice(),
            ),
            None => (None, self.search.reference.as_slice()),
        };
        let measured = measure_matched(
            key,
            &candidates,
            &Incumbent {
                specialization: &served.specialization,
                kernel: &served_kernel,
                points: &served_points,
            },
            points,
            Matching {
                deadline,
                settings,
                min_sample_seconds,
                rates,
                shuffle: &mut self.shuffle,
                clock: &self.clock,
                sequence: &mut self.sequence,
            },
            affected,
            baseline,
            Some(&mut self.samples),
            &mut self.outputs,
            Some(admission),
        );
        *measuring_seconds += began.elapsed().as_secs_f64();
        let mut interrupted = false;
        for ((candidate, formation), outcome) in candidates
            .into_iter()
            .zip(candidate_formations)
            .zip(measured)
        {
            match outcome {
                Ok(None) => interrupted = true,
                Ok(Some((measured, evidence))) => {
                    self.search
                        .record(&candidate.specialization, Some(measured.clone()));
                    let cost = weighing.cost(&measured, &self.search.reference);
                    ledger.measured(
                        candidate.specialization,
                        Some(formation),
                        candidate.kernel,
                        measured,
                        cost,
                        evidence,
                    );
                }
                Err(exclusion) => {
                    self.search.record(&candidate.specialization, None);
                    ledger.exclude(
                        Configuration::of(&candidate.specialization),
                        Some(formation),
                        Some(&candidate.kernel),
                        exclusion,
                    );
                }
            }
        }
        if interrupted {
            Err(WorkError::Expired)
        } else {
            Ok(())
        }
    }
}

impl GroupSearch {
    /// Ask `sweep`'s group for `specialization`, a change of `base`
    /// (measured at `baseline`), once: a configuration measured before is
    /// ranked at once, one never measured awaits its measurement, and one
    /// that could not be measured, or that cannot change the service cost
    /// ([`GroupSearch::inert`]), is neither.
    #[allow(clippy::too_many_arguments)]
    fn ask(
        &mut self,
        sweep: &mut Sweep,
        domain: &dyn plan::Domain,
        group: &plan::Group,
        weighing: &Weighing,
        base: &NativeSpecialization,
        baseline: &[PointMeasurement],
        specialization: Option<NativeSpecialization>,
    ) {
        self.requests += 1;
        let Some(specialization) = specialization else {
            return;
        };
        let assignment = group.assignment(&specialization);
        if sweep.asked.contains(&assignment)
            || self.inert(domain, &specialization, base, baseline)
        {
            return;
        }
        sweep.asked.insert(assignment.clone());
        let sequence = sweep.sequence;
        sweep.sequence += 1;
        let configuration = Configuration::of(&specialization);
        self.generated.insert(configuration.clone());
        match self.swept.get(&configuration) {
            Some(Some(measured)) => sweep.rank(
                group,
                assignment,
                configuration,
                weighing.cost(measured, &self.reference).total(),
                sequence,
            ),
            Some(None) => {}
            None => sweep
                .pending
                .push((sequence, configuration, specialization)),
        }
    }

    /// Take `sweep` of `group` under `base` (measured at `baseline`) as far
    /// as what was measured since it was last advanced allows: rank what
    /// was asked and has been measured, then ask on in the sweep's one
    /// order until enough awaits measurement. Each other value of each
    /// form parameter seeds a start of its own, so every form one form
    /// parameter from the base's is measured first, at the configuration
    /// of it nearest the base. Then each form's leader, the cheapest
    /// measured of its form, is asked for what is one parameter from it,
    /// the cheapest form's first, in rounds: the forms one form parameter
    /// from the leader's, each at the configuration nearest the leader,
    /// and then the leader's neighbours inside its own form. A round's
    /// leaders are those not asked before, and the next round begins when
    /// everything asked is measured. A neighbour that measures cheaper
    /// leads the next round; a form further from the base than one
    /// parameter is reached from the form between once that one has a
    /// leader; a form whose leader has nothing one parameter from it left
    /// unmeasured asks nothing more.
    fn advance(
        &mut self,
        sweep: &mut Sweep,
        domain: &dyn plan::Domain,
        group: &plan::Group,
        base: &NativeSpecialization,
        baseline: &[PointMeasurement],
        weighing: &Weighing,
        rest: bool,
    ) -> Result<(), TuneError> {
        for (sequence, configuration, specialization) in std::mem::take(&mut sweep.pending) {
            match self.swept.get(&configuration) {
                Some(Some(measured)) => sweep.rank(
                    group,
                    group.assignment(&specialization),
                    configuration,
                    weighing.cost(measured, &self.reference).total(),
                    sequence,
                ),
                Some(None) => {}
                None => sweep
                    .pending
                    .push((sequence, configuration, specialization)),
            }
        }
        let (sweep_chunk, sweep_ahead) = default_sweep_window();
        let wanted = sweep_chunk + sweep_ahead;
        // The form `coordinate` at `value` selects, at the configuration of
        // it nearest `from`.
        let form = |from: &NativeSpecialization, (coordinate, value): (usize, u64)| {
            domain
                .nearest(from, &group.parameters[coordinate..=coordinate], &[value])
                .map_err(planning)
        };
        let seed = sweep.seed.clone();
        for start in group.form_starts(&seed).skip(sweep.starts) {
            if sweep.pending.len() >= wanted {
                break;
            }
            sweep.starts += 1;
            let admitted = form(base, start)?;
            self.ask(sweep, domain, group, weighing, base, baseline, admitted);
        }
        loop {
            let mut round = match sweep.round.take() {
                Some(round) => round,
                // A round begins when everything asked is measured.
                None if !sweep.pending.is_empty() => break,
                None => {
                    let mut leaders = sweep
                        .leaders
                        .values()
                        .map(|(leader, cost, _)| (leader.clone(), *cost))
                        .collect::<Vec<_>>();
                    leaders.sort_by(|left, right| {
                        left.1
                            .total_cmp(&right.1)
                            .then_with(|| left.0.cmp(&right.0))
                    });
                    let leaders = leaders
                        .into_iter()
                        .map(|(leader, _)| leader)
                        .filter(|leader| sweep.expanded.insert(leader.clone()))
                        .collect::<Vec<_>>();
                    if leaders.is_empty() {
                        // Every leader's neighbourhood is measured: the
                        // rest of the group's assignments, a chunk at a
                        // time. One of them that measures cheapest of its
                        // form leads the next round, and its neighbourhood
                        // is asked for before the rest goes on. The groups
                        // take the rest in turn (`rest`), so none has its
                        // second chunk of it before every other its first.
                        if !rest {
                            break;
                        }
                        sweep.resting = true;
                        // The rest is what the domain admits under this
                        // sweep's base, walked as it is asked for: the
                        // base of a sweep is its boundary's, one for its
                        // life.
                        let at_start = group
                            .parameters
                            .iter()
                            .zip(&sweep.seed)
                            .fold(base.clone(), |held, (address, value)| address.set(held, *value));
                        if sweep.rest.is_none() {
                            let movable = self.active_coordinates(
                                domain,
                                group,
                                base,
                                baseline,
                                &sweep.seed,
                                &sweep.leaders,
                            )?;
                            sweep.rest = Some(RestWalk::over(movable));
                        }
                        let asked = sweep.asked.len();
                        while sweep.pending.len() < wanted {
                            let Some(assignment) = sweep
                                .rest
                                .as_mut()
                                .expect("rest walk initialized above")
                                .next(domain, group, &at_start, &sweep.seed, wanted)
                                .map_err(planning)?
                            else {
                                sweep.exhausted = true;
                                break;
                            };
                            if sweep.asked.contains(&assignment) {
                                continue;
                            }
                            let admitted = domain
                                .place(base, &group.parameters, &assignment)
                                .map_err(planning)?;
                            self.ask(sweep, domain, group, weighing, base, baseline, admitted);
                        }
                        // What was asked and had been measured under
                        // another base is ranked already and may lead.
                        if sweep.pending.is_empty() && sweep.asked.len() > asked {
                            continue;
                        }
                        break;
                    }
                    sweep.resting = false;
                    Round {
                        leaders,
                        leader: 0,
                        neighbour: 0,
                    }
                }
            };
            while round.leader < round.leaders.len() && sweep.pending.len() < wanted {
                let leader = &round.leaders[round.leader];
                // The leader as a whole configuration: what the forms one
                // parameter from it are nearest to. None when the leader
                // stands only with a parameter outside the group moved: it
                // has no configuration under this base to be near.
                let leading = domain
                    .place(base, &group.parameters, leader)
                    .map_err(planning)?;
                let mut steps = group
                    .form_starts(leader)
                    .map(Step::Form)
                    .chain(group.neighbours(leader).map(Step::Neighbour))
                    .skip(round.neighbour);
                let mut asked_all = false;
                while sweep.pending.len() < wanted {
                    let Some(step) = steps.next() else {
                        asked_all = true;
                        break;
                    };
                    round.neighbour += 1;
                    let admitted = match step {
                        Step::Form(start) => match &leading {
                            Some(leading) => form(leading, start)?,
                            None => None,
                        },
                        Step::Neighbour(neighbour) => domain
                            .place(base, &group.parameters, &neighbour)
                            .map_err(planning)?,
                    };
                    self.ask(sweep, domain, group, weighing, base, baseline, admitted);
                }
                if asked_all {
                    round.leader += 1;
                    round.neighbour = 0;
                }
            }
            if round.leader < round.leaders.len() {
                // Enough awaits measurement: the round goes on from here.
                sweep.round = Some(round);
                break;
            }
        }
        Ok(())
    }

    /// Name the next piece of the sweeps, coarse to fine, from everything
    /// measured so far; none when nothing is left.
    /// First the base of every boundary: the seed's group choices under
    /// each value of the parameters that choose which launch serves which
    /// rows, so every such value has a measurement at the rows it moves
    /// before any launch's mapping is refined. The boundaries' groups are
    /// then swept, the boundary with the cheapest base first (the default
    /// boundary when its base is within one percent of the cheapest). That
    /// order is fixed by the bases. Nearby changes of the leading
    /// boundary's groups come round-robin before deeper sweeps, so the
    /// pieces follow the order one uninterrupted search does. Every
    /// boundary with a measured base stays ranked by what was measured
    /// under it.
    ///
    /// Nothing of the declared domain exists before it is asked for here.
    /// A boundary is asked for one parameter from the leading one, so the
    /// bases follow the leader instead of the boundary parameters'
    /// product; a group is asked for the forms one form parameter from its
    /// seed's and then, of the cheapest measured of each form, the
    /// cheapest form first, for the forms one form parameter from it and
    /// the assignments one other parameter from it, so a group's sweep
    /// follows its leaders downhill and through the forms, and ends where
    /// everything one parameter from every form's leader is measured. The
    /// forms, the bases and the leading base's coverage are derived here
    /// each time, at a cost the declaration's structure fixes (the sum of
    /// its parameters' value counts); each group's sweep continues from
    /// where the last planning left it ([`Sweep`]), so what planning a
    /// piece costs follows what was measured since the last, never
    /// everything measured before, and never the domain's size.
    pub fn plan(&mut self, domain: &dyn plan::Domain) -> Result<Option<Piece>, TuneError> {
        self.proposed = None;
        self.ended = false;
        if !self.pending.is_empty() {
            return Ok(Some(Piece::Whole(self.pending.values().cloned().collect())));
        }
        let partition = self.partition.clone();
        let weighing = Weighing {
            weights: self.weights.clone(),
        };
        // Structurally different forms come before any refinement: one
        // representative of each form one form parameter from the
        // defaults, whether that parameter selects which launch serves
        // (a boundary) or the shape of a group's launches, and the
        // consumer's other hints with them. Their best settings of the
        // other parameters are unrelated to the defaults', so nothing
        // measured inside the default form says whether another form is
        // faster. A form two form parameters from the defaults is not
        // among them: it is reached from the form between, by the sweeps.
        self.structural = false;
        let hints = self.hints(domain)?;
        let mut forms = Vec::new();
        for coordinate in 0..partition.boundary.len() {
            if !partition.boundary_forms[coordinate] {
                continue;
            }
            for value in &partition.boundary_values[coordinate] {
                if *value != self.default_boundary[coordinate] {
                    forms.extend(self.representative(
                        domain,
                        &hints,
                        &partition.boundary[coordinate],
                        *value,
                    )?);
                }
            }
        }
        for group in &partition.groups {
            for (coordinate, value) in group.form_starts(&group.assignment(&self.seed)) {
                forms.extend(self.representative(
                    domain,
                    &hints,
                    &group.parameters[coordinate],
                    value,
                )?);
            }
        }
        forms.extend(hints);
        let mut named = BTreeSet::from([Configuration::of(&self.seed)]);
        for form in forms {
            let configuration = Configuration::of(&form);
            if !named.insert(configuration.clone())
                || self.inert(domain, &form, &self.seed, &self.reference)
            {
                continue;
            }
            self.generated.insert(configuration.clone());
            if !self.swept.contains_key(&configuration) {
                self.propose_whole(&form);
            }
        }
        if self.named() {
            self.structural = true;
            return Ok(self.proposed.take());
        }
        let mut boundaries: Vec<Boundary> = Vec::new();
        let mut bases_ready = true;
        // Each base: its cost, its boundary, its measurement and its
        // configuration. The default boundary's is the seed.
        let seed_cost = weighing.cost(&self.reference, &self.reference).total();
        let mut bases = vec![(
            seed_cost,
            self.default_boundary.clone(),
            self.reference.clone(),
            self.seed.clone(),
        )];
        let lead =
            |bases: &mut Vec<(f64, Vec<u64>, Vec<PointMeasurement>, NativeSpecialization)>,
             default_boundary: &[u64]| {
                bases.sort_by(|left, right| left.0.total_cmp(&right.0));
                if let Some(default_index) = bases
                    .iter()
                    .position(|(_, boundary, _, _)| boundary == default_boundary)
                {
                    if bases[default_index].0 <= bases[0].0 * 1.01 {
                        let preferred = bases.remove(default_index);
                        bases.insert(0, preferred);
                    }
                }
            };
        // The boundaries one parameter from the leading base, again from
        // each base that takes the lead, until the leader's are all asked.
        let mut expanded = BTreeSet::<Vec<u64>>::new();
        loop {
            lead(&mut bases, &self.default_boundary);
            let leader = bases[0].1.clone();
            if !expanded.insert(leader.clone()) {
                break;
            }
            for boundary in partition.boundary_neighbours(&leader) {
                if bases.iter().any(|(_, known, _, _)| *known == boundary) {
                    continue;
                }
                let admitted = domain
                    .nearest(&self.seed, &partition.boundary, &boundary)
                    .map_err(planning)?;
                let Some(base) = admitted else {
                    continue;
                };
                let configuration = Configuration::of(&base);
                self.generated.insert(configuration.clone());
                match self.swept.get(&configuration).cloned() {
                    Some(Some(measured)) => {
                        let cost = weighing.cost(&measured, &self.reference).total();
                        bases.push((cost, boundary, measured, base));
                    }
                    Some(None) => {}
                    None => {
                        bases_ready = false;
                        self.propose_whole(&base);
                    }
                }
            }
        }
        // Cover the coordinates of the leading boundary before a deep sweep
        // of any group, skipping every configuration already measured or
        // excluded and every change that cannot change the service cost.
        // The coverage is the present leader's, derived here each time and
        // owed only while it leads: until every base asked for is measured
        // the leader is not settled and nothing is asked under it, and
        // what was covered under a base that led before owes nothing once
        // another leads (its assignments are still its own sweeps'). The
        // coverage candidates are one piece: they are formed together.
        if bases_ready {
            let (_, _, baseline, base) = &bases[0];
            for specialization in coverage_order(domain, &partition.groups, base)? {
                if self.inert(domain, &specialization, base, baseline) {
                    continue;
                }
                let configuration = Configuration::of(&specialization);
                self.generated.insert(configuration.clone());
                if !self.swept.contains_key(&configuration) {
                    self.propose_whole(&specialization);
                }
            }
        }
        if self.named() {
            // Do not assemble every downhill group while a base or the
            // leader's coverage awaits measurement.
            return Ok(self.proposed.take());
        }
        // The boundaries the bases stand at: a combination is asked for
        // under each of them.
        let based = bases
            .iter()
            .map(|(_, boundary, _, _)| boundary.clone())
            .collect::<Vec<_>>();
        // The sweeps are advanced until one names work. What the leaders'
        // neighbourhoods do not reach is asked of one group at a time, the
        // groups in turn: a pass that names nothing gives the turn to the
        // next group, and when every group has had it and named nothing,
        // every sweep has asked for all its group declares.
        let turns = partition.groups.len().max(1);
        let mut passes = 0;
        loop {
            boundaries.clear();
            let turn = self.rest_turn % turns;
            self.rest_turn += 1;
            passes += 1;
            for (base_cost, boundary, baseline, base) in bases.iter().cloned() {
                let mut choices = partition
                    .groups
                    .iter()
                    .map(|group| group.assignment(&base))
                    .collect::<Vec<_>>();
                let mut score = base_cost;
                for (group_index, group) in partition.groups.iter().enumerate() {
                    let seed = group.assignment(&base);
                    // The group's sweep under this base continues from
                    // where the last planning left it: what was asked then
                    // is not asked again.
                    let key = (boundary.clone(), group_index);
                    let mut sweep = self.sweeps.remove(&key).unwrap_or_else(|| {
                        Sweep::new(group, seed.clone(), Configuration::of(&base), base_cost)
                    });
                    let advanced = self.advance(
                        &mut sweep,
                        domain,
                        group,
                        &base,
                        &baseline,
                        &weighing,
                        group_index == turn,
                    );
                    if advanced.is_ok() && !sweep.pending.is_empty() {
                        // One chunk is a piece; what follows it is asked
                        // for from what it measures.
                        let pending = sweep
                            .pending
                            .iter()
                            .map(|(_, _, specialization)| specialization.clone())
                            .collect::<Vec<_>>();
                        let (sweep_chunk, _) = default_sweep_window();
                        let (ready, rest) = pending.split_at(pending.len().min(sweep_chunk));
                        self.propose_sweep(group_index, &baseline, ready, rest);
                    }
                    choices[group_index] = sweep.best.0.clone();
                    score += sweep.best.1 - base_cost;
                    self.sweeps.insert(key, sweep);
                    advanced?;
                    // Later groups are always advanced, whatever was named.
                }
                boundaries.push((score, boundary, choices));
            }
            if self.proposed.is_some() || passes == turns {
                break;
            }
        }
        boundaries.sort_by(|left, right| left.0.total_cmp(&right.0));
        // A boundary moves work between launches. Prefer the default band split
        // when its apparent loss is within one percent of the leading score.
        if let Some(default_index) = boundaries
            .iter()
            .position(|(_, boundary, _)| *boundary == self.default_boundary)
        {
            if boundaries[default_index].0 <= boundaries[0].0 * 1.01 {
                let preferred = boundaries.remove(default_index);
                boundaries.insert(0, preferred);
            }
        }
        // Inside a group's sweep the candidates measured so far are ranked,
        // while later groups retain their defaults, and the boundaries no
        // sweep reached stand at their bases. Group scores generate
        // combinations; only a whole configuration actually measured can
        // lead.
        let seed = Configuration::of(&self.seed);
        for (_, _, choices) in &boundaries {
            for candidate_boundary in &based {
                let (parameters, values) = partition.assembled(choices, candidate_boundary);
                if let Some(candidate) = domain
                    .place(&self.seed, &parameters, &values)
                    .map_err(planning)?
                {
                    let configuration = Configuration::of(&candidate);
                    if !self.swept.contains_key(&configuration) && configuration != seed {
                        self.generated.insert(configuration.clone());
                        self.pending.insert(configuration, candidate);
                    }
                }
            }
        }
        // A sweep named above comes before the combinations it may change.
        let piece = self.proposed.take().or_else(|| {
            (!self.pending.is_empty())
                .then(|| Piece::Whole(self.pending.values().cloned().collect()))
        });
        // The one place planning names nothing: every return above names a
        // piece, and here every group has had its turn at the rest of its
        // domain under every base and none has anything awaiting
        // measurement. The search is exhausted exactly then.
        self.ended = piece.is_none();
        debug_assert!(
            !self.ended
                || self
                    .sweeps
                    .values()
                    .all(|sweep| sweep.exhausted && sweep.pending.is_empty()),
            "a search that names nothing has a sweep with work left"
        );
        Ok(piece)
    }
}

/// Digest of everything about an entry's implementation on `device`'s
/// backend that its tuning depends on besides the device: the declaration
/// (parameters and their domains, `where`, launches, scratch) and, for Metal,
/// CUDA and Vulkan, the source rendered for the defaults at these bindings
/// and static values (the asset with its inlined includes, and the ABI
/// prefix); for CPU, the compiled implementation's digest (its asset, the
/// CPU library files of its source root and the Seismic CPU library version).
/// Embedders key stored tuning results with it.
pub fn implementation_digest(
    device: &Arc<DeviceInner>,
    module: &CheckedModule,
    entry: EntryId,
    bindings: &ElementBindings,
    statics: &NativeSpecialization,
    cpu: Option<&'static CpuNativeKernels>,
) -> Result<String, TuneError> {
    let backend = super::backend_name(&device.kind);
    let cache_key = super::ImplementationDigestKey {
        stable: super::entry_info(module, entry).stable,
        bindings: bindings.clone(),
        statics: statics.clone(),
        asset: super::NativeAssetKey::of(module, entry, backend),
        cpu_digest: if backend == BackendName::Cpu {
            cpu.map(|kernels| kernels.digest)
        } else {
            None
        },
    };
    if let Some(cached) = device
        .implementation_digests
        .lock()
        .expect("implementation-digest cache lock is never poisoned")
        .get(&cache_key)
    {
        return Ok(cached.clone());
    }
    let entry_name = super::entry_name(module, entry);
    // The declaration at the bindings as the device offers its defaults: a
    // stored result is qualified against them.
    let implementation = super::offered_cached(device, module, entry, bindings).ok_or_else(|| {
        TuneError::Declaration(format!(
            "`{entry_name}` has no native implementation for `{}`",
            backend.as_str()
        ))
    })?;
    let implementation = implementation.as_ref();
    let default = implementation
        .default_specialization(statics)
        .map_err(|error| TuneError::Declaration(error.to_string()))?;
    let mut digest = Sha256::new();
    update_declaration_digest(&mut digest, module, &entry_name, implementation);
    // Backends whose implementations are rendered source; CPU implementations
    // are compiled into the binary and identified by their compiled digest.
    let dialect = match &device.kind {
        crate::backends::OpenedKind::Cpu(_) => {
            let kernels = cpu.ok_or_else(|| {
                TuneError::Declaration(format!(
                    "`{entry_name}` has no compiled CPU native functions in this build"
                ))
            })?;
            digest.update(kernels.digest.as_bytes());
            None
        }
        #[cfg(target_os = "macos")]
        crate::backends::OpenedKind::Metal(opened) => Some(super::metal_dialect(opened)),
        crate::backends::OpenedKind::Cuda(opened) => Some(super::cuda_dialect(opened)),
        #[cfg(not(target_os = "macos"))]
        crate::backends::OpenedKind::Vulkan(opened) => {
            Some(super::abi::Dialect::Vulkan(opened.features()))
        }
    };
    if let Some(dialect) = dialect {
        let cached = super::cached_logical_entry(device, module, entry, bindings)
            .map_err(|error| TuneError::Declaration(error.to_string()))?;
        let asset = module.native_asset(entry, backend).ok_or_else(|| {
            TuneError::Declaration(format!(
                "native asset of `{entry_name}` is absent from the module"
            ))
        })?;
        digest.update(
            super::abi::render_source(
                dialect,
                &cached.logical,
                bindings,
                implementation,
                &default,
                asset,
            )
            .as_bytes(),
        );
    }
    let hex = crate::telemetry::hex(&digest.finalize());
    device
        .implementation_digests
        .lock()
        .expect("implementation-digest cache lock is never poisoned")
        .insert(cache_key, hex.clone());
    Ok(hex)
}

/// Digest of an entry's kernel on `backend` without an opened device: what a
/// measurement of its formed default program is a function of besides the
/// executor (whose identity carries the device and its normalized driver) and
/// the configuration measured. It covers the formed declaration (excluding
/// `source_path` and non-default tuning `params` search lists), the element
/// bindings by storage name, the default specialization's static and parameter
/// values, the backend, and, for Metal, CUDA and Vulkan, the source rendered
/// for the defaults at these bindings and static values (with `metal_tensor_ops`
/// on Metal, so devices with Metal 4 tensor operations digest their actual
/// rendered source); for CPU, the compiled implementation's digest. Vulkan is
/// not rendered where it is not built (macOS).
///
/// The toolchain that compiles the source is in the key where nothing else
/// names it. CUDA's NVRTC is loaded from its own directory
/// (`SEISMIC_NVRTC_DIRECTORY`) and changes without a driver change, so its
/// release and this build's compile options are digested; NVRTC that
/// cannot be loaded is an error. Vulkan's shader compiler is built into
/// this binary, so its release, SPIR-V target and seal passes are digested
/// (`seismic_vulkan::formation::compiler`). Metal's compiler is the
/// operating system's, named by the OS major release in the executor's
/// identity. CPU kernels are compiled into the binary, named by their digest.
pub fn kernel_digest(
    backend: BackendName,
    metal_tensor_ops: bool,
    module: &CheckedModule,
    entry: EntryId,
    bindings: &ElementBindings,
    statics: &NativeSpecialization,
    cpu: Option<&'static CpuNativeKernels>,
) -> Result<String, PrepareError> {
    let entry_name = super::entry_name(module, entry);
    let declaration = |detail: String| {
        PrepareError::Preparation(
            seismic_compiler::errors::PreparationError::NativeSpecialization(detail),
        )
    };
    let implementation = module
        .native_implementation_at(entry, backend, bindings)
        .ok_or_else(|| {
            declaration(format!(
                "`{entry_name}` has no native implementation for `{}`",
                backend.as_str()
            ))
        })?;
    // A kernel's identity names a backend, not a device. When the
    // declaration has a device-free default, digest that default; when its
    // defaults read the device, validate that every static is present and
    // digest the statics alongside the declaration's own digest (which
    // already hashes every parameter's default AST and launch geometry).
    let specialization = match implementation.default_specialization_without_device(statics) {
        Some(result) => result.map_err(|error| declaration(error.to_string()))?,
        None => {
            if let Some(name) = implementation
                .statics
                .iter()
                .find(|name| statics.static_value(name).is_none())
            {
                return Err(declaration(
                    seismic_lang::checked::NativeSpecializationError::MissingStatic(name.clone())
                        .to_string(),
                ));
            }
            statics.clone()
        }
    };
    let mut digest = Sha256::new();
    digest.update(b"kernel-identity-v2");
    digest.update(backend.as_str().as_bytes());
    update_kernel_declaration_digest(&mut digest, &entry_name, implementation);
    for (parameter, representation) in bindings.iter() {
        let storage = seismic_lang::registry::representation_info(representation).name;
        digest.update(format!("{parameter:?}={storage:?};").as_bytes());
    }
    digest.update(format!("{specialization:?}").as_bytes());
    let dialect = match backend {
        BackendName::Cpu => {
            let kernels = cpu.ok_or_else(|| {
                declaration(format!(
                    "`{entry_name}` has no compiled CPU native functions in this build"
                ))
            })?;
            digest.update(kernels.digest.as_bytes());
            None
        }
        BackendName::Metal => Some(super::abi::Dialect::Metal(
            super::abi::MetalFeatures::unopened(metal_tensor_ops),
        )),
        BackendName::Cuda => {
            // NVRTC is loaded from a directory of its own and can change
            // without the driver: its release and this build's options
            // compile the source. It needs no device to be asked.
            let (major, minor) = seismic_cuda::nvrtc::release()
                .map_err(|error| declaration(format!("NVRTC is unavailable: {error}")))?;
            digest.update(format!("nvrtc {major}.{minor};").as_bytes());
            digest.update(seismic_cuda::nvrtc::COMPILE_OPTIONS.join(" ").as_bytes());
            Some(super::abi::Dialect::Cuda(super::abi::CudaFeatures::unopened()))
        }
        // The lane count is a value the prefix states, not a feature: any
        // one renders the same source otherwise.
        #[cfg(any(not(target_os = "macos"), test, feature = "coverage"))]
        BackendName::Vulkan => {
            digest.update(seismic_vulkan::formation::compiler().as_bytes());
            Some(super::abi::Dialect::Vulkan(
                super::abi::vulkan::VulkanFeatures {
                    subgroup_lanes: 32,
                    float16: false,
                    matrix: false,
                    matrix_hardware: false,
                    wide_accumulators: false,
                    mixed_dot: false,
                    f32_atomic_add: false,
                    shared_int64_atomics: false,
                    maximal_reconvergence: false,
                    device: seismic_lang::device::UniversalGpuProperties::floor(
                        BackendName::Vulkan,
                    ),
                },
            ))
        }
        #[cfg(not(any(not(target_os = "macos"), test, feature = "coverage")))]
        BackendName::Vulkan => {
            return Err(declaration(
                "Vulkan sources are not rendered on this host".into(),
            ));
        }
    };
    if let Some(dialect) = dialect {
        let logical = module
            .entry(entry, bindings)
            .map_err(PrepareError::Source)?;
        let asset = module.native_asset(entry, backend).ok_or_else(|| {
            declaration(format!(
                "native asset of `{entry_name}` is absent from the module"
            ))
        })?;
        digest.update(
            super::abi::render_source(
                dialect,
                &logical,
                bindings,
                implementation,
                &specialization,
                asset,
            )
            .as_bytes(),
        );
    }
    Ok(crate::telemetry::hex(&digest.finalize()))
}

/// Digest only the parts of `implementation` that affect the formed default
/// program: launch geometry, barriers, scratch, record bindings, repeats,
/// formation, and segment layout. Excludes `declared_in`, `source_path`
/// (native source content is digested via `render_source`), tuning `params`
/// search domains (default values are digested via `default`), `constraint`,
/// `elements`, and tuning-only launch flags (`alike`, `staging`).
fn update_kernel_declaration_digest(
    digest: &mut Sha256,
    entry_name: &str,
    implementation: &NativeImplementation,
) {
    let NativeImplementation {
        entry: _,
        backend,
        declared_in: _,
        source_path: _,
        statics,
        params: _,
        elements: _,
        records,
        launch_records,
        constraint: _,
        scratch,
        launches,
        repeat,
        formation,
        segments,
        ordered_segments,
    } = implementation;
    digest.update(b"kernel-declaration-v1");
    digest.update(format!("{entry_name:?}").as_bytes());
    digest.update(format!("{:?}", (backend, statics, records, scratch, repeat)).as_bytes());
    for launch in launches {
        let seismic_lang::checked::NativeLaunch {
            kernel,
            params: _,
            reads,
            alike: _,
            staging: _,
            when,
            groups,
            grid,
            conditions,
            group_extent,
            shared_bytes,
            resident,
        } = launch;
        digest.update(
            format!(
                "{:?}",
                (
                    kernel,
                    reads,
                    when,
                    groups,
                    grid,
                    conditions,
                    group_extent,
                    shared_bytes,
                    resident,
                )
            )
            .as_bytes(),
        );
    }
    if !launch_records.is_empty() {
        digest.update(format!("{launch_records:?}").as_bytes());
    }
    if let Some(formation) = formation {
        digest.update(format!("{formation:?}").as_bytes());
    }
    if let Some(segments) = segments {
        digest.update(format!("segments {segments:?}").as_bytes());
    }
    if ordered_segments.iter().any(|ordered| *ordered) {
        digest.update(format!("ordered_segments {ordered_segments:?}").as_bytes());
    }
}

/// Checked entry IDs carry a process-local owner. A tuning result names the
/// declaration's values and the entry's content, never that owner. The
/// content is what the entry's meaning depends on and nothing else of its
/// module ([`seismic_lang::ids::EntryContent`]): an edit to another entry
/// keeps this one's stored results, and an edit to anything it may call
/// does not. Where the declaring file was read from is not the
/// implementation either: a build canonicalizes its sources to absolute
/// paths, so the same sources built in another directory must keep their
/// stored results. The native source the declaration names is digested by
/// content, rendered for the entry.
fn update_declaration_digest(
    digest: &mut Sha256,
    module: &CheckedModule,
    entry_name: &str,
    implementation: &NativeImplementation,
) {
    // Every field of the declaration but its process-local entry and the
    // label of the file it sits in: a field added to it is in the digest
    // or named here.
    let NativeImplementation {
        entry,
        backend,
        declared_in: _,
        source_path,
        statics,
        params,
        elements,
        records,
        launch_records,
        constraint,
        scratch,
        launches,
        repeat,
        formation,
        segments,
        ordered_segments,
    } = implementation;
    digest.update(b"native-declaration-v3");
    digest.update(format!("{entry_name:?}").as_bytes());
    digest.update(
        format!(
            "{:?}",
            (
                backend, source_path, statics, params, elements, records, constraint,
                scratch, launches, repeat,
            )
        )
        .as_bytes(),
    );
    // An empty list names nothing a declaration forms, so it digests as
    // nothing: a declaration's identity changes only with what it forms.
    if !launch_records.is_empty() {
        digest.update(format!("{launch_records:?}").as_bytes());
    }
    // Likewise a formation: only a declaration that forms operands names one.
    if let Some(formation) = formation {
        digest.update(format!("{formation:?}").as_bytes());
    }
    // And a grouping: only a segmented projection's declaration names one.
    if let Some(segments) = segments {
        digest.update(format!("segments {segments:?}").as_bytes());
    }
    if ordered_segments.iter().any(|ordered| *ordered) {
        digest.update(format!("ordered_segments {ordered_segments:?}").as_bytes());
    }
    // A stable entry identity names the whole module, with the paths its
    // sources were built from; the content names the entry's closure alone.
    digest.update(b"checked-entry-content-v1");
    digest.update(super::entry_info(module, *entry).content.digest());
}

/// Fix the parameters a unit's statics value (a parameter its bindings
/// leave inapplicable beyond one value): the search takes each at that value
/// alone, which must be one the declaration offers.
fn fix(
    implementation: &mut NativeImplementation,
    params: &BTreeMap<String, u64>,
) -> Result<(), TuneError> {
    for (name, value) in params {
        let parameter = implementation
            .params
            .iter_mut()
            .find(|parameter| parameter.name == *name)
            .ok_or_else(|| TuneError::Domain(format!("no parameter `{name}` is declared")))?;
        if !parameter.values.contains(value) {
            return Err(TuneError::Domain(format!(
                "`{name}` is fixed at {value}, which its declared values {:?} do not offer",
                parameter.values
            )));
        }
        // Its one value is its default and its reference.
        parameter.fix(*value);
    }
    Ok(())
}

/// Replace parameter domains for a survey, each a widening of the
/// declared values, so each default, resolved before
/// ([`seismic_lang::checked::OnDevice::with_defaults_at`]), stays listed.
fn widen(
    implementation: &mut NativeImplementation,
    domains: &BTreeMap<String, Vec<u64>>,
) -> Result<(), TuneError> {
    for (name, values) in domains {
        let parameter = implementation
            .params
            .iter_mut()
            .find(|parameter| parameter.name == *name)
            .ok_or_else(|| TuneError::Domain(format!("no parameter `{name}` is declared")))?;
        if let Some(dropped) = parameter.values.iter().find(|value| !values.contains(value)) {
            return Err(TuneError::Domain(format!(
                "widened values of `{name}` must keep every declared value; {dropped} is missing"
            )));
        }
        parameter.values = values.clone();
    }
    Ok(())
}

/// The configuration records of a tuning run and the points they were
/// measured at.
struct Records {
    points: Vec<PointRecord>,
    records: Vec<ConfigurationRecord>,
    /// The choices served in turn ([`TuningResult::served`]).
    served: Vec<Configuration>,
    /// What the unit observed of its candidates against its default.
    observations: Vec<NumericalObservation>,
}

/// One entry's survey.
struct Tuned<'s> {
    formation: &'s Formation<'s>,
    domain: &'s SurveyDomain,
    statics: &'s NativeSpecialization,
    default: &'s NativeSpecialization,
    requirement: &'s NumericalRequirement,
    ground: &'s Ground,
}

type Tuning = (Records, NativeSpecialization, TuningMethod, TuningTime);

impl Tuned<'_> {
    /// Measure the work of every surveyed configuration at each point
    /// ([`super::survey`]): the defaults, then, point by point, the first
    /// configuration running each work forecast there that no
    /// configuration measured before runs, each formed and measured at
    /// every point, where work measured before is not measured again.
    fn survey(
        &self,
        points: &[PreparedPoint<'_>],
        plan: SurveyPlan,
        report: &mut dyn FnMut(SurveyProgress),
    ) -> Result<Tuning, TuneError> {
        let options = Sampling {
            samples: plan.samples,
            min_sample_seconds: plan.min_sample_seconds,
        };
        let mut time = TuningTime::default();
        // A survey measures and times every configuration whatever its
        // verdict, and prices nothing.
        let mut surveyor = PointSurveyor::new(self.formation.implementation, false, self.formation.charges);
        // A survey resolves no comparison and names no error rate. Its
        // device is raised at the rate one of its samples stands for: what
        // the samples of a point can tell apart at all.
        let settings = SearchSettings {
            error_rate: 1. / plan.samples.max(2) as f64,
        };
        let mut admission = Observed::default();
        let validator = &self.ground.validator;
        // The unit's programs as its search forms them: launches formed
        // separately from held launch programs, or programs formed whole,
        // the canonical program's among them.
        let mut programs = Programs::of(self.formation.implementation.launch_scoped());
        programs.grounded(self.formation.implementation, self.default, &self.ground.kernel);
        let rows = self.domain.rows(self.statics, self.default)?;
        // The configurations measured, and at each point those that run
        // each forecast work there. Two configurations forecast to run the
        // same work at a point run the same work there
        // ([`SurveyDomain::forecast`]).
        let mut standing = Vec::new();
        let mut covering = vec![HashMap::<LaunchKey, Vec<usize>>::new(); rows.len()];
        let stand = |specialization: &NativeSpecialization,
                     standing: &mut Vec<NativeSpecialization>,
                     covering: &mut [HashMap<LaunchKey, Vec<usize>>]| {
            for (point, covering) in covering.iter_mut().enumerate() {
                covering
                    .entry(self.domain.forecast(specialization, point))
                    .or_default()
                    .push(standing.len());
            }
            standing.push(specialization.clone());
        };
        stand(self.default, &mut standing, &mut covering);
        for (point, surveyed) in rows.iter().enumerate() {
            for row in &surveyed.rows {
                if !covering[point].contains_key(&row.key) {
                    stand(&row.configuration, &mut standing, &mut covering);
                }
            }
        }
        let mut progress = SurveyProgress {
            configurations: standing.len(),
            formed: 0,
            measured: 0,
        };
        report(progress);
        // Each configuration's artifact and measurement at every point, or
        // why it could not be formed or measured; a batch is as many as
        // form at once.
        let mut measured = Vec::with_capacity(standing.len());
        for batch in standing.chunks(formation_threads(usize::MAX)) {
            let began = Instant::now();
            let kernels = programs.form(self.formation, batch, &[])?;
            time.forming_seconds += began.elapsed().as_secs_f64();
            progress.formed += batch.len();
            report(progress);
            for (specialization, kernel) in batch.iter().zip(kernels) {
                let began = Instant::now();
                measured.push(kernel.and_then(|kernel| {
                    match surveyor.measure(
                        self.formation.implementation,
                        &kernel,
                        points,
                        specialization,
                        &options,
                        &settings,
                        Some(&mut admission),
                        Deadline::default(),
                    ) {
                        Ok(measurements) => Ok((kernel.artifact().0.clone(), measurements)),
                        Err(WorkError::Failed(exclusion)) => Err(exclusion),
                        Err(WorkError::Expired) => unreachable!("a survey has no deadline"),
                    }
                }));
                time.measuring_seconds += began.elapsed().as_secs_f64();
            }
            progress.measured += batch.len();
            report(progress);
        }
        // Configurations forecast to run the same work at a point were
        // measured running the same work there.
        for (point, covering) in covering.iter().enumerate() {
            for (forecast, covering) in covering {
                let mut keys = covering.iter().filter_map(|&standing| match &measured[standing] {
                    Ok((_, measurements)) => Some(&measurements[point].key),
                    Err(_) => None,
                });
                if let Some(first) = keys.next() {
                    assert!(
                        keys.all(|key| key == first),
                        "configurations forecast to run {forecast:?} at `{}` ran different work there",
                        points[point].label
                    );
                }
            }
        }
        let observations = validator.observations();
        let observed = observations
            .iter()
            .enumerate()
            .map(|(index, observation)| ((observation.point.as_str(), &observation.key), index))
            .collect::<HashMap<_, _>>();
        let reference = self.ground.reference_artifact();
        let parameters = super::survey::surveyed_parameters(&self.domain.implementation);
        let surveyed = rows
            .into_iter()
            .enumerate()
            .map(|(point, surveyed)| {
                let label = points[point].label.as_str();
                // Each work once: measured, by its key; excluded, by the
                // work it was forecast to be.
                let mut found = HashMap::<(bool, LaunchKey), usize>::new();
                let mut work = Vec::new();
                let rows = surveyed
                    .rows
                    .into_iter()
                    .map(|row| {
                        let covering = &covering[point][&row.key];
                        let at = covering
                            .iter()
                            .copied()
                            .find(|&standing| measured[standing].is_ok())
                            .unwrap_or(covering[0]);
                        let (id, outcome, artifact) = match &measured[at] {
                            Ok((artifact, measurements)) => {
                                let measurement = measurements[point].clone();
                                ((true, measurement.key.clone()), WorkOutcome::Measured(measurement), Some(artifact.clone()))
                            }
                            Err(exclusion) => ((false, row.key.clone()), WorkOutcome::Excluded(exclusion.clone()), None),
                        };
                        let index = *found.entry(id).or_insert_with(|| {
                            let observation = match (&outcome, &artifact) {
                                (WorkOutcome::Measured(measurement), Some(artifact)) if artifact != reference => Some(
                                    *observed
                                        .get(&(label, &measurement.key))
                                        .expect("a candidate is observed under its key at every point it is measured"),
                                ),
                                _ => None,
                            };
                            work.push(SurveyedWork {
                                configuration: Configuration::of(&standing[at]),
                                artifact,
                                observation,
                                outcome,
                            });
                            work.len() - 1
                        });
                        SurveyedRow { values: row.values, work: index }
                    })
                    .collect();
                SurveyedPoint {
                    leading: surveyed
                        .leading
                        .iter()
                        .map(|(launch, name)| {
                            parameters
                                .iter()
                                .position(|parameter| parameter.launch == *launch && parameter.name == *name)
                                .expect("a leading parameter is surveyed")
                        })
                        .collect(),
                    rows,
                    work,
                }
            })
            .collect();
        let record = SurveyRecord {
            parameters,
            defaults: Configuration::of(self.default),
            formed: standing.len(),
            points: surveyed,
            plan: self.domain.plan.clone(),
        };
        let index = SurveyIndex::new(&record);
        let defaults = index
            .composed(&record.defaults)
            .expect("the defaults run work of their own at every point");
        if let Outcome::Excluded(exclusion) = &defaults.outcome {
            return Err(TuneError::NoValidatedCandidate(vec![exclusion.clone()]));
        }
        // The survey serves the configuration of least demand-weighted time
        // its requirement admits at every point; the rest is its record.
        let demand = points.iter().map(|point| point.weight).collect::<Vec<_>>();
        let chosen = index
            .best(|point, work| match &record.points[point].work[work] {
                SurveyedWork { outcome: WorkOutcome::Measured(measurement), observation, .. }
                    if observation
                        .is_none_or(|observation| admit(&observations[observation], self.requirement).is_ok()) =>
                {
                    Some(if demand[point] > 0. { demand[point] * measurement.median_seconds } else { 0. })
                }
                _ => None,
            })
            .ok_or_else(|| TuneError::Reference("no measured configuration is admitted".into()))?;
        let mut records = vec![defaults];
        let mut served = vec![record.defaults.clone()];
        if chosen != record.defaults {
            records.push(index.composed(&chosen).expect("the chosen configuration is of the record's domain"));
            served.push(chosen.clone());
        }
        time.validating_seconds += points.iter().map(|p| p.validation_seconds()).sum::<f64>();
        Ok((
            Records {
                points: labels(points),
                records,
                served,
                observations,
            },
            chosen.specialization(),
            TuningMethod::Survey {
                samples: plan.samples,
                record,
            },
            time,
        ))
    }
}

/// The declared invocation demand never changes when discovery is incomplete.
fn point_records(points: &[PointState]) -> Vec<PointRecord> {
    points
        .iter()
        .map(|point| PointRecord {
            label: point.spec.label.clone(),
            weight: point.spec.weight,
            class: point.spec.class.clone(),
        })
        .collect()
}

/// A plan that failed: its declaration cannot be planned.
fn planning(error: plan::PlanError) -> TuneError {
    TuneError::Declaration(format!("native launch plan: {error:?}"))
}

/// The plan a unit's search orders `implementation`'s domain at `shapes`
/// by, and how it keys its points: over the groups of launches that run
/// together where launches are formed separately, over the one group of
/// the whole program, less its unserved parameters
/// ([`unserved_parameters`]), where it is formed whole. A search plans by
/// it, and a survey records it for a replay of the search.
fn search_plan(
    implementation: &OnDevice,
    statics: &NativeSpecialization,
    shapes: &[PointShape],
) -> Result<(plan::TuningPartition, Keying), TuneError> {
    if implementation.launch_scoped() {
        let partition = plan::partition(implementation, statics, shapes).map_err(planning)?;
        let keying = Keying::Launches(partition.boundary.clone());
        return Ok((partition, keying));
    }
    let (unserved, points) = unserved_parameters(implementation, statics, shapes)?;
    let parameters = implementation
        .params
        .iter()
        .filter(|parameter| !unserved.contains(&plan::ParameterAddress::Entry(parameter.name.clone())))
        .map(|parameter| (parameter.name.clone(), parameter.values.clone(), parameter.form))
        .collect::<Vec<_>>();
    Ok((
        plan::whole(&parameters, implementation.launches.len(), points),
        Keying::Whole(Influence::of(implementation)),
    ))
}

/// Parameters read only by launches that no admissible configuration
/// activates at any of `shapes`: an entry parameter only such launches read,
/// and every parameter of such a launch. Nothing measures them and no
/// validation runs their code, so a search keeps their defaults. A parameter
/// no launch reads affects every launch and is never one of them. With them,
/// the launches each of `shapes` can run.
fn unserved_parameters(
    implementation: &OnDevice,
    statics: &NativeSpecialization,
    shapes: &[PointShape],
) -> Result<(Vec<plan::ParameterAddress>, Vec<plan::PlannedPoint>), TuneError> {
    let points = plan::partition(implementation, statics, shapes)
        .map_err(planning)?
        .points;
    let active = points
        .iter()
        .flat_map(|point| point.active.iter().copied())
        .collect::<std::collections::BTreeSet<_>>();
    let influence = Influence::of(implementation);
    let entries = implementation
        .params
        .iter()
        .map(|parameter| &parameter.name)
        .filter(|name| {
            !influence.everywhere.contains(name)
                && influence
                    .launches
                    .iter()
                    .enumerate()
                    .all(|(launch, reads)| !reads.contains(name) || !active.contains(&launch))
        })
        .map(|name| plan::ParameterAddress::Entry(name.clone()));
    let launches = implementation
        .launches
        .iter()
        .enumerate()
        .filter(|(launch, _)| !active.contains(launch))
        .flat_map(|(ordinal, launch)| {
            launch
                .params
                .iter()
                .map(move |parameter| plan::ParameterAddress::Launch {
                    ordinal,
                    name: parameter.name.clone(),
                })
        });
    Ok((entries.chain(launches).collect(), points))
}

/// What a survey measures at its points ([`super::survey`]): at each point,
/// each assignment of the parameters that decide the work there (every
/// entry parameter, and every parameter of each launch that can run there)
/// that an admissible configuration running work of its own takes. A
/// configuration that moves a parameter off its default which no launch it
/// runs at any point reads runs, at every point, the work of the
/// configuration with that parameter at its default: same launches, same
/// keys ([`Influence`]); the survey takes no such configuration. The domain
/// holds every parameter no admissible configuration can make read at a
/// point ([`unserved_parameters`]) at its default.
struct SurveyDomain {
    /// The unit's implementation with its unserved parameters fixed.
    implementation: OnDevice,
    influence: Influence,
    /// How the unit's points are keyed, as its surveyor keys them.
    keying: Keying,
    shapes: Vec<PointShape>,
    /// The plan the unit's search orders the declared domain by
    /// ([`search_plan`]), which the record keeps for a replay.
    plan: plan::TuningPartition,
}

/// The assignments a survey takes at one point.
struct SurveyedRows {
    /// The parameters that decide the work there, in declaration order.
    leading: Vec<(Option<usize>, String)>,
    /// In the declaration's walk order with the leading parameters first.
    rows: Vec<SurveyedAssignment>,
}

/// One assignment of a point's leading parameters.
struct SurveyedAssignment {
    values: Vec<u64>,
    /// The first configuration of the survey that takes it.
    configuration: NativeSpecialization,
    /// The work it runs at the point, as forecast
    /// ([`SurveyDomain::forecast`]).
    key: LaunchKey,
}

impl SurveyDomain {
    fn of(
        implementation: &OnDevice,
        statics: &NativeSpecialization,
        default: &NativeSpecialization,
        shapes: Vec<PointShape>,
    ) -> Result<Self, TuneError> {
        let (unserved, _) = unserved_parameters(implementation, statics, &shapes)?;
        let (plan, _) = search_plan(implementation, statics, &shapes)?;
        let walked = implementation
            .owned()
            .adjusted::<std::convert::Infallible>(|walked| {
                for address in &unserved {
                    let parameter = match address {
                        plan::ParameterAddress::Entry(name) => walked
                            .params
                            .iter_mut()
                            .find(|parameter| parameter.name == *name),
                        plan::ParameterAddress::Launch { ordinal, name } => walked.launches[*ordinal]
                            .params
                            .iter_mut()
                            .find(|parameter| parameter.name == *name),
                    }
                    .expect("an unserved parameter is declared");
                    let value = address.value(default);
                    parameter.fix(value);
                }
                Ok(())
            })
            .unwrap();
        Ok(Self {
            influence: Influence::of(&walked),
            keying: Keying::of(&walked),
            implementation: walked,
            shapes,
            plan,
        })
    }

    /// Each point's assignments: for each assignment of its leading
    /// parameters that an admissible configuration running work of its own
    /// takes, the first such configuration. A prefix of the walk that
    /// already does not run work of its own ([`Self::runs_its_own`]) is not
    /// extended, nor one whose leading assignment was taken: the walk
    /// follows the assignments, never the product of the domains of the
    /// launches that do not decide the point's work.
    fn rows(
        &self,
        statics: &NativeSpecialization,
        default: &NativeSpecialization,
    ) -> Result<Vec<SurveyedRows>, TuneError> {
        (0..self.shapes.len())
            .map(|point| {
                let leading = self.leading(statics, point);
                let addresses = leading
                    .iter()
                    .map(|(launch, name)| (*launch, name.as_str()))
                    .collect::<Vec<_>>();
                let mut rows = Vec::new();
                self.implementation
                    .walk_admitted_within(
                        statics,
                        &addresses,
                        |prefix| self.runs_its_own(prefix, default),
                        |configuration| {
                            rows.push(SurveyedAssignment {
                                values: addresses
                                    .iter()
                                    .map(|(launch, name)| {
                                        match launch {
                                            None => configuration.param(name),
                                            Some(launch) => configuration.launch_param(*launch, name),
                                        }
                                        .expect("a walked configuration values every parameter")
                                    })
                                    .collect(),
                                key: self.forecast(configuration, point),
                                configuration: configuration.clone(),
                            });
                            true
                        },
                    )
                    .map_err(|error| TuneError::Declaration(error.to_string()))?;
                Ok(SurveyedRows { leading, rows })
            })
            .collect()
    }

    /// The parameters that decide the work at `point`, in declaration
    /// order: every entry parameter, and every parameter of each launch
    /// whose condition the point does not refuse whatever the parameters of
    /// more than one value.
    fn leading(&self, statics: &NativeSpecialization, point: usize) -> Vec<(Option<usize>, String)> {
        let implementation = &self.implementation;
        let shape = &self.shapes[point];
        let dimension = |name: &str| shape.dimensions.get(name).copied().or_else(|| statics.static_value(name));
        let one = |parameter: &NativeParameter| (parameter.values.len() == 1).then(|| parameter.values[0]);
        let entries = implementation.params.iter().map(|parameter| (None, parameter.name.clone()));
        let launches = implementation.launches.iter().enumerate().filter(|(_, launch)| {
            launch.when.as_ref().is_none_or(|when| {
                let parameter = |name: &str| {
                    launch
                        .params
                        .iter()
                        .find(|parameter| parameter.name == name)
                        .or_else(|| implementation.params.iter().find(|parameter| parameter.name == name))
                        .and_then(one)
                };
                when.decided(&dimension, &parameter) != Some(false)
            })
        });
        entries
            .chain(launches.flat_map(|(ordinal, launch)| {
                launch.params.iter().map(move |parameter| (Some(ordinal), parameter.name.clone()))
            }))
            .collect()
    }

    /// The work `specialization` runs at `point` as the declaration
    /// forecasts it: keyed as the surveyor keys a measurement, over the
    /// launches whose condition there does not refuse it. A launch runs only
    /// where its condition holds, and what else decides whether it does
    /// (its groups, the host's words) reads only what the key holds, so two
    /// configurations forecast to run the same work there run the same
    /// work, whichever the launches that do run.
    fn forecast(&self, specialization: &NativeSpecialization, point: usize) -> LaunchKey {
        let working = (0..self.implementation.launches.len())
            .filter(|&launch| self.runs_at(specialization, launch, &self.shapes[point]))
            .collect();
        self.keying.key(&self.implementation, working, specialization)
    }

    /// Whether every parameter `specialization` moves off `default` is read
    /// by a launch it may run at one of the points. Of a prefix of a
    /// configuration (some parameters unassigned) it is false only when it
    /// is false of every configuration extending it: a moved parameter stays
    /// moved, and a launch whose condition reads an unassigned parameter may
    /// run ([`Self::runs_at`]), while one the prefix shows does not run at
    /// any point runs at none whatever the rest.
    fn runs_its_own(
        &self,
        specialization: &NativeSpecialization,
        default: &NativeSpecialization,
    ) -> bool {
        let running = (0..self.implementation.launches.len())
            .filter(|&launch| self.shapes.iter().any(|shape| self.runs_at(specialization, launch, shape)))
            .collect::<Vec<_>>();
        let entries = specialization
            .params()
            .iter()
            .filter(|(name, value)| default.param(name) != Some(**value))
            .all(|(name, _)| {
                self.influence.everywhere.contains(name)
                    || running
                        .iter()
                        .any(|launch| self.influence.launches[*launch].contains(name))
            });
        entries
            && specialization
                .launch_params()
                .iter()
                .filter(|((launch, name), value)| {
                    default.launch_param(*launch, name) != Some(**value)
                })
                .all(|((launch, _), _)| running.contains(launch))
    }

    /// Whether `specialization` may run launch `launch` at `shape`: unless
    /// its condition is false there. A condition the point cannot decide is
    /// taken to hold.
    fn runs_at(&self, specialization: &NativeSpecialization, launch: usize, shape: &PointShape) -> bool {
        let Some(when) = &self.implementation.launches[launch].when else {
            return true;
        };
        let parameter = |name: &str| {
            specialization
                .launch_param(launch, name)
                .or_else(|| specialization.param(name))
        };
        let dimension = |name: &str| {
            shape
                .dimensions
                .get(name)
                .copied()
                .or_else(|| specialization.static_value(name))
        };
        when.holds(&dimension, &parameter).unwrap_or(true)
    }
}

fn labels(points: &[PreparedPoint<'_>]) -> Vec<PointRecord> {
    points
        .iter()
        .map(|point| PointRecord {
            label: point.label.clone(),
            weight: point.weight,
            class: point.class.clone(),
        })
        .collect()
}

/// Ordinal and name of every `&mut` tensor parameter.
fn mutable_parameters(logical: &LogicalEntry) -> Vec<(usize, String)> {
    logical
        .schema()
        .parameters()
        .iter()
        .enumerate()
        .filter(|(_, parameter)| {
            matches!(
                parameter.kind,
                ParameterKind::Tensor { access, .. } if access.writer() == Some(Writer::Device)
            )
        })
        .map(|(ordinal, parameter)| (ordinal, parameter.name.clone()))
        .collect()
}

pub(super) fn prepare_message(error: PrepareError) -> String {
    match error {
        PrepareError::Source(error) => error.to_string(),
        PrepareError::Preparation(error) => error.to_string(),
    }
}

fn point_measurement(label: &str, key: LaunchKey, timing: &PointTiming<'_>) -> PointMeasurement {
    let measurement = timing.measurement();
    PointMeasurement {
        point: label.to_owned(),
        key,
        median_seconds: measurement.median,
        deviation_seconds: measurement.deviation,
        samples: measurement.samples,
        repetitions: measurement.repetitions,
        rotation_bytes: timing.rotation_bytes(),
    }
}

#[cfg(test)]
mod tests {
    /// A capacity refusal is a typed refusal however it reaches the source;
    /// every other error fails the build.
    #[test]
    fn allocation_capacity_is_a_refused_build_and_other_errors_fail_it() {
        use super::{BuildError, CallError, ExecutionError, TensorError};
        let capacity = || ExecutionError::AllocationCapacity {
            required: 96u64.into(),
            available: 32,
        };
        let refused = BuildError::Refused {
            required: 96,
            available: 32,
        };
        assert_eq!(BuildError::from(capacity()), refused);
        assert_eq!(
            BuildError::from(TensorError::Execution(capacity())),
            refused
        );
        assert_eq!(BuildError::from(CallError::Execution(capacity())), refused);
        assert!(matches!(
            BuildError::from(ExecutionError::AllocationFailed("driver".into())),
            BuildError::Failed(_)
        ));
    }

    /// A point build refused partway through must still release the source's
    /// partially-built inputs so caches (imported weights, shared planes)
    /// drop what no unit owns.
    #[test]
    fn build_point_releases_source_when_build_is_refused() {
        use crate::api::tensor::TensorInner;
        struct RefusingSource<'a> {
            charges: &'a Charges,
            held: Option<TensorInner>,
            released: Vec<usize>,
        }
        impl PointSource<'static> for RefusingSource<'_> {
            fn release(&mut self, point: usize) {
                self.held = None;
                self.released.push(point);
            }
            fn points(&self) -> Vec<PointSpec> {
                vec![PointSpec {
                    label: "m1".into(),
                    weight: 1.0,
                    class: None,
                    cost: 1.0,
                    census: true,
                }]
            }
            fn build(&mut self, _point: usize) -> Result<PointInputs<'static>, BuildError> {
                // Simulate a point build that allocates device memory before a
                // later allocation is refused for capacity.
                self.held = Some(TensorInner::zeros(
                    self.charges,
                    seismic_lang::registry::dense(seismic_lang::types::DType::F32),
                    &[16],
                )?);
                Err(BuildError::Refused {
                    required: 1024,
                    available: 128,
                })
            }
        }
        let devices = crate::devices::Devices::discover(&[]).unwrap();
        let device = devices
            .open_backend(BackendName::Cuda)
            .or_else(|_| devices.open_backend(BackendName::Cpu))
            .unwrap();
        let charges = crate::memory::Charges::tally(&device);
        let before = device.allocated();
        let spec = PointSpec {
            label: "m1".into(),
            weight: 1.0,
            class: None,
            cost: 1.0,
            census: true,
        };
        let mut source = RefusingSource {
            charges: &charges,
            held: None,
            released: Vec::new(),
        };
        let mut resident = Observed::default();
        let built = build_point(&charges, &mut source, &spec, 0, &mut resident).unwrap();
        assert!(built.is_none());
        assert_eq!(source.released, vec![0]);
        assert!(source.held.is_none());
        assert_eq!(device.allocated(), before);
        assert!(resident.longest() >= 1024.0);
    }

    #[test]
    fn workload_rotation_requires_distinct_present_witnesses() {
        assert_eq!(WorkloadRotation::All.indices(4).unwrap(), vec![0, 1, 2, 3]);
        assert_eq!(
            WorkloadRotation::Selected(vec![2, 0]).indices(4).unwrap(),
            vec![2, 0]
        );
        assert!(WorkloadRotation::Selected(vec![]).indices(4).is_err());
        assert!(WorkloadRotation::Selected(vec![1, 1]).indices(4).is_err());
        assert!(WorkloadRotation::Selected(vec![4]).indices(4).is_err());
        assert!(WorkloadRotation::All.indices(0).is_err());
    }

    use super::*;

    fn priced(seconds: f64, unpriced: usize) -> Quote {
        Quote {
            priced: Duration::from_secs_f64(seconds),
            unpriced,
        }
    }

    /// Work starts only when its whole price fits what remains; an
    /// operation of a class never observed is late once what remains after
    /// the priced operations is less than the longest operation the load
    /// has completed, for each such operation.
    #[test]
    fn work_starts_only_when_its_whole_price_fits_and_unpriced_work_is_never_late() {
        let second = Duration::from_secs(1);
        assert!(priced(1., 0).fits(second, second * 30));
        assert!(!priced(1.5, 0).fits(second, Duration::ZERO));
        // One unpriced operation: the longest completed operation must fit.
        assert!(priced(1., 1).fits(second * 3, second * 2));
        assert!(!priced(1., 1).fits(second * 3, second * 3));
        assert!(!priced(0., 2).fits(second * 3, second * 2));
        // Before anything was observed the whole budget remains.
        assert!(priced(0., 3).fits(second, Duration::ZERO));
        // A class is priced by the mean of its own observations.
        let mut class = Observed::default();
        assert_eq!(class.price(), None);
        class.observe(1.);
        class.observe(3.);
        assert_eq!((class.price(), class.longest()), (Some(2.), 3.));
        let mut quote = Quote::default();
        quote.add(class.price(), 2);
        quote.add(None, 1);
        assert_eq!(quote, priced(4., 1));
        assert_eq!(quote.forecast(), None);
        assert_eq!(priced(4., 0).forecast(), Some(second * 4));
    }

    /// The rounds of a comparison of which `ahead` were ahead and `behind`
    /// behind.
    fn tally(ahead: u32, behind: u32) -> Tally {
        let mut tally = Tally::default();
        for _ in 0..ahead {
            tally.observe(-1.);
        }
        for _ in 0..behind {
            tally.observe(1.);
        }
        tally
    }

    /// There is one notion of a resolved lead: a challenger's matched
    /// rounds beside the choice served now say it leads. However fast it
    /// read, a challenger whose rounds have resolved nothing is a nominal
    /// lead, owed rounds and not a promotion; one whose rounds resolved a
    /// trail is dropped however fast it read; and rounds beside a choice
    /// since replaced resolve nothing about the one that replaced it.
    #[test]
    fn a_round_groups_each_point_with_the_served_choice_there() {
        let settings = SearchSettings { error_rate: 0.05 };
        let pairing = |terms: Vec<(usize, f64)>| Pairing {
            incumbent: terms.iter().map(|(_, weight)| weight).sum(),
            terms,
            reused: 0.,
            complete: true,
            evidence: Tally::default(),
            admitted: 7,
            taken: 0,
            ahead: true,
        };
        // Slots 0 and 1: two challengers at one point, beside slot 3.
        // Slot 2: the first challenger at another point, beside slot 4.
        let mut rounds = Matched {
            settings: &settings,
            partner: vec![Some(3), Some(3), Some(4), None, None],
            ratios: vec![Vec::new(); 5],
            pairings: vec![pairing(vec![(0, 1.), (2, 1.)]), pairing(vec![(1, 1.)])],
        };
        // The served choice is sampled once at a point, in one group with
        // every challenger sampled beside it there.
        assert_eq!(rounds.next(), vec![vec![3, 0, 1], vec![4, 2]]);
        // The first challenger reads 10% faster at both points, the second
        // 10% slower: the second's part ends with this round, and only the
        // first could be served.
        rounds.sampled(&[(3, 1.), (0, 0.9), (1, 1.1), (4, 2.), (2, 1.8)]);
        assert_eq!(rounds.ratio(0).0, 0.9);
        assert_eq!(rounds.ratio(2).0, 0.9);
        assert!(rounds.pairings[0].ahead && !rounds.pairings[1].ahead);
        assert_eq!(rounds.next(), vec![vec![3, 0], vec![4, 2]]);
    }

    #[test]
    fn a_lead_is_resolved_by_matched_rounds_beside_the_served_choice() {
        let mut recorded = recorded(1);
        let at = |challenger: usize, seconds: f64| timed(1, |_| challenger as u64, |_| seconds);
        // Read 40% faster in its one round.
        let read_fast = recorded.compared(1, at(1, 0.6), tally(1, 0));
        assert_eq!(recorded.ledger.leader(), None);
        assert_eq!(
            recorded
                .ledger
                .nominal()
                .map(|(nominal, _)| nominal.clone()),
            Some(read_fast.clone())
        );
        // Six rounds ahead resolve nothing at one in twenty; seven do.
        let six = recorded.compared(2, at(2, 0.7), tally(6, 0));
        assert_eq!(recorded.ledger.leader(), None);
        let seven = recorded.compared(3, at(3, 0.7), tally(7, 0));
        assert_eq!(recorded.ledger.leader(), Some(&seven));
        // Read twice as fast, and its rounds resolved a trail.
        let trailing = recorded.compared(4, at(4, 0.5), tally(0, 7));
        assert_eq!(
            recorded.ledger.contender(&trailing).standing,
            ContenderStanding::Trailing
        );
        assert_eq!(
            recorded
                .ledger
                .nominal()
                .map(|(nominal, _)| nominal.clone()),
            Some(read_fast.clone())
        );
        // The resolved leader is promoted. The rounds of the others were
        // beside the defaults: none of them leads the new choice by them.
        let stale = recorded.compared(5, at(5, 0.5), tally(7, 0));
        assert_eq!(recorded.ledger.leader(), Some(&stale));
        let ledger = &mut recorded.ledger;
        ledger.promote(seven);
        ledger.rerank();
        assert_eq!(ledger.leader(), None);
        // Their measured costs still rank them: the cheapest is the
        // nominal lead, and the one that trailed stays dropped.
        assert_eq!(
            ledger.nominal().map(|(nominal, _)| nominal.clone()),
            Some(stale)
        );
        assert!(matches!(
            ledger.contender(&six).standing,
            ContenderStanding::Measured { .. }
        ));
        assert_eq!(
            ledger.contender(&trailing).standing,
            ContenderStanding::Trailing
        );
    }

    /// The leader owed its conversion is the measured challenger gaining
    /// most on the served choice, by however little. One
    /// that fails its conversion gives way to the next; the defaults are
    /// the reference and are never a challenger; a challenger that costs
    /// as much as the served choice, or more, leads nothing.
    #[test]
    fn only_the_winner_is_covered_and_a_failure_gives_way_to_the_next() {
        let cost = |form: u64, total: f64| {
            Cost::new(vec![(
                LaunchKey {
                    launches: vec![0],
                    values: [("FORM".to_owned(), form)].into(),
                },
                total,
            )])
        };
        let served = cost(0, 1.);
        let measured = [
            (1usize, cost(1, 0.8)),
            (2, cost(2, 0.7)),
            (3, cost(3, 0.99)),
            (4, cost(4, 1.)),
            (5, cost(5, 1.01)),
        ];
        let leader = |standing: &[usize]| {
            leading(
                &served,
                measured
                    .iter()
                    .filter(|(index, _)| standing.contains(index))
                    .map(|(index, cost)| (index, cost)),
            )
            .copied()
        };
        // The cheapest leads: it alone is confirmed and covered.
        assert_eq!(leader(&[1, 2, 3, 4, 5]), Some(2));
        // It failed and no longer stands as measured: the next leads.
        assert_eq!(leader(&[1, 3, 4, 5]), Some(1));
        // One percent below the served choice leads: no margin is asked.
        assert_eq!(leader(&[3, 4, 5]), Some(3));
        // At the served choice's cost, or above it, nothing leads.
        assert_eq!(leader(&[4, 5]), None);
        assert_eq!(leader(&[]), None);
        // Once a leader serves, the rest must beat it, not the defaults.
        assert_eq!(leading(&cost(2, 0.7), [(&1usize, &cost(1, 0.8))]), None);
    }

    /// No margin is asked of a challenger: one that is faster than the
    /// served choice by less than 2% in every round is a nominal lead from
    /// its first round, leads once the sign test resolves, in the fewest
    /// rounds there are, and is then the leader owed its conversion, which
    /// promotes it.
    #[test]
    fn a_challenger_faster_by_less_than_two_percent_in_every_round_is_promoted() {
        let settings = SearchSettings { error_rate: 0.05 };
        let fewest = Tally::default().fewest(settings.error_rate);
        assert_eq!(fewest, 7);
        // One challenger at one point, in slot 0, beside the served choice
        // in slot 1.
        let mut rounds = Matched {
            settings: &settings,
            partner: vec![Some(1), None],
            ratios: vec![Vec::new(); 2],
            pairings: vec![Pairing {
                terms: vec![(0, 1.)],
                reused: 0.,
                incumbent: 1.,
                complete: true,
                evidence: Tally::default(),
                admitted: fewest,
                taken: 0,
                ahead: true,
            }],
        };
        // Between 0.5% and 1.9% faster in each round, never 2%.
        let gains = [0.019, 0.005, 0.012, 0.008, 0.015, 0.01, 0.006];
        for (round, gain) in gains.iter().enumerate() {
            assert_eq!(rounds.next(), vec![vec![1, 0]], "admitted round {round}");
            assert_eq!(
                rounds.pairings[0].evidence.verdict(settings.error_rate),
                None
            );
            rounds.sampled(&[(1, 2e-3), (0, 2e-3 * (1. - gain))]);
        }
        let pairing = &rounds.pairings[0];
        assert!(pairing.ahead);
        assert_eq!(pairing.taken, fewest);
        let evidence = pairing.evidence;
        assert_eq!(evidence.verdict(settings.error_rate), Some(Verdict::Leads));
        // Resolved: its part of the session is over.
        assert!(rounds.next().is_empty());
        let ratio = rounds.ratio(0).0;
        assert!(ratio > 0.98 && ratio < 1., "{ratio}");

        // Its one-round reading is a nominal lead, owed rounds; the same
        // reading with its resolved rounds is the leader owed a conversion.
        let mut recorded = recorded(1);
        let at = |challenger: usize| timed(1, |_| challenger as u64, |_| ratio);
        let read = recorded.compared(1, at(1), tally(1, 0));
        assert_eq!(recorded.ledger.leader(), None);
        assert_eq!(
            recorded
                .ledger
                .nominal()
                .map(|(nominal, _)| nominal.clone()),
            Some(read)
        );
        let resolved = recorded.compared(2, at(2), evidence);
        assert_eq!(recorded.ledger.leader(), Some(&resolved));
        // The conversion's promotion: it serves, and nothing measured
        // beside the defaults leads it.
        let ledger = &mut recorded.ledger;
        ledger.promote(resolved);
        ledger.rerank();
        assert_eq!(ledger.leader(), None);
        assert!(ledger.nominal().is_none());
    }

    /// The rule the ledger's ranking keeps: of the `measured` configurations,
    /// the one gaining most on `incumbent` over the points that tell them
    /// apart ([`Cost::gain_over`]), ties to the smaller configuration (the
    /// ledger's set order). Computed over all of them: what the ledger's
    /// ranking is checked against.
    fn best_gain<'c, 'm, C: Ord>(
        incumbent: &Cost,
        measured: impl IntoIterator<Item = (&'c C, &'m Cost)>,
    ) -> Option<&'c C> {
        measured
            .into_iter()
            .min_by(|left, right| {
                let gain = |cost: &Cost| cost.gain_over(incumbent);
                gain(right.1)
                    .total_cmp(&gain(left.1))
                    .then_with(|| left.0.cmp(right.0))
            })
            .map(|(configuration, _)| configuration)
    }

    /// The leader owed its conversion by that rule among the `measured`
    /// configurations whose cost is below `incumbent`'s. A leader that fails
    /// gives way to the next; one that is promoted becomes the incumbent the
    /// rest must beat.
    fn leading<'c, 'm, C: Ord>(
        incumbent: &Cost,
        measured: impl IntoIterator<Item = (&'c C, &'m Cost)>,
    ) -> Option<&'c C> {
        best_gain(
            incumbent,
            measured
                .into_iter()
                .filter(|(_, cost)| cost.improves_on(incumbent)),
        )
    }

    use seismic_lang::checked::{SourceFile, SourceSet, check_source};
    use seismic_lang::registry::BackendName;

    use super::super::test_support::{declared, CountedDomain, V41_ATTENTION_DECODE};

    fn shapes(rows: &[u64]) -> Vec<PointShape> {
        rows.iter()
            .map(|rows| PointShape {
                label: format!("m{rows}"),
                dimensions: BTreeMap::from([("N".into(), *rows)]),
            })
            .collect()
    }

    /// The declared domain of `implementation` keyed as launches formed
    /// separately are, with the boundary of `partition`.
    fn launches(partition: &plan::TuningPartition) -> Keying {
        Keying::Launches(partition.boundary.clone())
    }

    #[test]
    fn coverage_reaches_later_groups_before_refining_the_first_and_skips_what_cannot_matter() {
        let bands = (1..=3)
            .map(|rows| {
                format!(
                    "    launch band{rows} when N == {rows}:\n        params (WIDTH in [8, 4, 16] default 8, ROWS in [1, 2] default 1)\n        threadgroups (ceil_div(N, WIDTH * ROWS), 1, 1)\n        threads_per_threadgroup (WIDTH * 32, 1, 1)\n"
                )
            })
            .collect::<String>();
        let implementation = declared(&bands);
        let statics = NativeSpecialization::new();
        let default = implementation.default_specialization_without_device(&statics).unwrap().unwrap();
        let partition = plan::partition(&implementation, &statics, &shapes(&[1, 2, 3])).unwrap();
        let keying = launches(&partition);
        let domain = Declared {
            implementation: &implementation,
            keying: &keying,
        };
        let order = coverage_order(&domain, &partition.groups, &default).unwrap();
        // Which launch a start changes, and to what.
        let changed = |start: &NativeSpecialization| {
            (0..3)
                .find(|launch| {
                    ["ROWS", "WIDTH"].iter().any(|name| {
                        start.launch_param(*launch, name) != default.launch_param(*launch, name)
                    })
                })
                .unwrap()
        };
        // Each group's first nearby change before any group's second; ROWS
        // has no lower value, WIDTH one on each side.
        assert_eq!(
            order.iter().map(changed).collect::<Vec<_>>(),
            [0, 1, 2, 0, 1, 2, 0, 1, 2]
        );
        assert_eq!(order[0].launch_param(0, "ROWS"), Some(2));
        assert_eq!(order[4].launch_param(1, "WIDTH"), Some(4));
        assert_eq!(order[7].launch_param(1, "WIDTH"), Some(16));
        // Asked again, the order is the same: a continuation that skips
        // what was measured preserves the uninterrupted order.
        assert_eq!(
            coverage_order(&domain, &partition.groups, &default).unwrap(),
            order
        );
        // Each band works at its own point, and the third point has no
        // serving demand: no change of the third band can change the
        // service cost, and none is worth forming. The one rule says so of
        // each candidate by the key it is forecast to run under.
        let reference = (0..3)
            .map(|point| PointMeasurement {
                point: format!("m{}", point + 1),
                key: keying.key(&implementation, vec![point], &default),
                ..measured(1., 0.)
            })
            .collect::<Vec<_>>();
        let mut search = GroupSearch::new(
            partition,
            default.clone(),
            reference.clone(),
            vec![1., 1., 0.],
            Vec::new(),
        );
        assert_eq!(
            order
                .iter()
                .filter(|start| !search.inert(&domain, start, &default, &reference))
                .map(changed)
                .collect::<Vec<_>>(),
            [0, 1, 0, 1, 0, 1]
        );
        let Some(Piece::Whole(first)) = search.plan(&domain).unwrap() else {
            panic!("the first piece is the coverage");
        };
        assert_eq!(
            first.iter().map(changed).collect::<Vec<_>>(),
            [0, 1, 0, 1, 0, 1]
        );
    }

    /// The rule for what is not worth forming is one rule under either
    /// keying: a program formed whole whose parameter only a launch that
    /// does no work where there is demand reads is skipped exactly as a
    /// separately formed launch's parameter is.
    #[test]
    fn a_change_that_cannot_change_served_work_is_not_formed_under_either_keying() {
        let implementation = declared(
            "    params (NEAR in [1, 2] default 1, FAR in [1, 2] default 1)\n    launch small when N < 8:\n        threadgroups (ceil_div(N, NEAR), 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n    launch large when N >= 8:\n        threadgroups (ceil_div(N, FAR), 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n",
        );
        assert!(!implementation.launch_scoped());
        let statics = NativeSpecialization::new();
        let default = implementation.default_specialization_without_device(&statics).unwrap().unwrap();
        let shapes = shapes(&[4, 16]);
        let (unserved, points) = unserved_parameters(&implementation, &statics, &shapes).unwrap();
        assert!(unserved.is_empty());
        let keying = Keying::Whole(Influence::of(&implementation));
        let domain = Declared {
            implementation: &implementation,
            keying: &keying,
        };
        let parameters = implementation
            .params
            .iter()
            .map(|parameter| {
                (
                    parameter.name.clone(),
                    parameter.values.clone(),
                    parameter.form,
                )
            })
            .collect::<Vec<_>>();
        let reference = [0usize, 1]
            .map(|launch| PointMeasurement {
                point: format!("m{launch}"),
                key: keying.key(&implementation, vec![launch], &default),
                ..measured(1., 0.)
            })
            .to_vec();
        // Demand at the small rows alone.
        let mut search = GroupSearch::new(
            plan::whole(&parameters, 2, points),
            default.clone(),
            reference.clone(),
            vec![1., 0.],
            Vec::new(),
        );
        let near = default.clone().with_param("NEAR", 2);
        let far = default.clone().with_param("FAR", 2);
        assert!(!search.inert(&domain, &near, &default, &reference));
        assert!(search.inert(&domain, &far, &default, &reference));
        let mut asked = Vec::new();
        // Up to where the leaders' neighbourhoods are measured: what is
        // asked after that is the rest of the domain.
        while let Some(piece) = search.plan(&domain).unwrap().filter(|_| !search.resting()) {
            for challenger in piece.challengers() {
                asked.push((challenger.param("NEAR"), challenger.param("FAR")));
                let key = keying.key(&implementation, vec![0], challenger);
                search.record(
                    challenger,
                    Some(vec![
                        PointMeasurement {
                            key,
                            ..reference[0].clone()
                        },
                        reference[1].clone(),
                    ]),
                );
            }
        }
        assert_eq!(asked, [(Some(2), Some(1))]);
    }

    #[test]
    fn coverage_respects_coupled_admissibility_and_deduplicates() {
        // Only diagonal assignments are admissible: neither coordinate can
        // change alone. A coupled start covers both coordinates once.
        let implementation = declared(
            "    params (LEFT in [2, 1, 4] default 2, RIGHT in [2, 1, 4] default 2)\n    where LEFT == RIGHT\n    launch gemv:\n        threadgroups (ceil_div(N, LEFT * RIGHT), 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n",
        );
        let statics = NativeSpecialization::new();
        let default = implementation.default_specialization_without_device(&statics).unwrap().unwrap();
        let partition = plan::partition(&implementation, &statics, &shapes(&[4])).unwrap();
        let keying = launches(&partition);
        let domain = Declared {
            implementation: &implementation,
            keying: &keying,
        };
        let starts = coordinate_starts(&domain, &partition.groups[0], &default).unwrap();
        assert_eq!(
            starts
                .iter()
                .map(|start| (start.param("LEFT"), start.param("RIGHT")))
                .collect::<Vec<_>>(),
            [(Some(1), Some(1)), (Some(4), Some(4))]
        );
    }

    /// The rest of a one-group declaration's domain from its defaults, as
    /// the walk asks for it, `batch` assignments at a time; and, to compare
    /// it with, the same found by brute force: every declared assignment
    /// the declaration places, but the start, in the order nearest the
    /// start first (fewer changed coordinates, then the changed
    /// coordinates' list, then their values' declared positions).
    fn rest_of(body: &str, batch: usize) -> (Vec<Vec<u64>>, Vec<Vec<u64>>) {
        let implementation = declared(body);
        let statics = NativeSpecialization::new();
        let seed = implementation.default_specialization_without_device(&statics).unwrap().unwrap();
        let partition = plan::partition(&implementation, &statics, &shapes(&[1])).unwrap();
        assert_eq!(partition.groups.len(), 1);
        let group = &partition.groups[0];
        let start = group.assignment(&seed);
        let domain = Declared { implementation: &implementation, keying: &Keying::Launches(Vec::new()) };
        let mut walk = RestWalk::new(&group.values, &start);
        let mut rest = Vec::new();
        while let Some(assignment) = walk.next(&domain, group, &seed, &start, batch).unwrap() {
            rest.push(assignment);
        }
        let declared = group.values.iter().fold(vec![Vec::new()], |prefixes: Vec<Vec<u64>>, values| {
            prefixes
                .iter()
                .flat_map(|prefix| {
                    values.iter().map(move |value| {
                        let mut longer = prefix.clone();
                        longer.push(*value);
                        longer
                    })
                })
                .collect()
        });
        let mut eager = declared
            .into_iter()
            .filter(|assignment| *assignment != start)
            .filter(|assignment| {
                plan::TuningPartition::place(&implementation, &seed, &group.parameters, assignment)
                    .unwrap()
                    .is_some()
            })
            .map(|assignment| {
                let changed = (0..start.len())
                    .filter(|&coordinate| assignment[coordinate] != start[coordinate])
                    .collect::<Vec<_>>();
                let choice = changed
                    .iter()
                    .map(|&coordinate| {
                        group.values[coordinate].iter().position(|value| *value == assignment[coordinate]).unwrap()
                    })
                    .collect::<Vec<_>>();
                ((changed.len(), changed, choice), assignment)
            })
            .collect::<Vec<_>>();
        eager.sort();
        (rest, eager.into_iter().map(|(_, assignment)| assignment).collect())
    }

    /// What a search asks for after its leaders' neighbourhoods is the
    /// admissible assignments but the start, the declared ones nearest the
    /// start first: one coordinate changed, then two, each in the
    /// declaration's order of coordinates and of values; exactly the order
    /// of sorting them all, however many the domain is asked for at once.
    #[test]
    fn the_rest_of_a_group_is_walked_nearest_the_start_first() {
        let walked = |body: &str| {
            let (rest, eager) = rest_of(body, 1);
            for batch in [2, 3, 1000] {
                assert_eq!(rest_of(body, batch).0, rest, "asked {batch} at a time");
            }
            assert_eq!(rest, eager, "the walk keeps the order of sorting the rest");
            rest
        };
        assert_eq!(
            walked(concat!(
                "    launch gemv:\n",
                "        params (A in [1, 2, 3] default 1, B in [7] default 7, C in [4, 5] default 4)\n",
                "        threadgroups (ceil_div(N, A * B * C), 1, 1)\n",
                "        threads_per_threadgroup (32, 1, 1)\n",
            )),
            [
                // One coordinate changed, then two; the second coordinate
                // has no other value.
                vec![2, 7, 4],
                vec![3, 7, 4],
                vec![1, 7, 5],
                vec![2, 7, 5],
                vec![3, 7, 5],
            ]
        );
        assert!(walked(concat!(
            "    launch gemv:\n",
            "        params (A in [1] default 1)\n",
            "        threadgroups (ceil_div(N, A), 1, 1)\n",
            "        threads_per_threadgroup (32, 1, 1)\n",
        )).is_empty());
        // A start that is not the first declared value; only what is
        // admitted, the start's other values in declaration order.
        let rest = walked(concat!(
            "    params (A in [1, 2, 3, 4] default 2, B in [5, 6, 7] default 7, \
             D in [8, 9] default 8, E in [1, 2, 3] default 3)\n",
            "    where (A + B + E) % 3 == 0\n",
            "    launch gemv:\n",
            "        threadgroups (ceil_div(N, A * B * D * E), 1, 1)\n",
            "        threads_per_threadgroup (32, 1, 1)\n",
        ));
        assert_eq!(rest.len(), 4 * 3 * 2 * 3 / 3 - 1, "every admitted assignment but the start");
        assert_eq!(&rest[..3], [vec![2, 7, 9, 3], vec![1, 5, 8, 3], vec![3, 6, 8, 3]]);
        // Declared values out of numeric order, a start in the middle of
        // each, and restrictions coupling the coordinates, one of which
        // empties the sets changing both A and B.
        let rest = walked(concat!(
            "    params (A in [3, 1, 2] default 1, B in [9, 5, 7] default 5, C in [2, 6, 4] default 6)\n",
            "    where (A + B + C < 14 or A + B + C > 14) and (A == 1 or B == 5)\n",
            "    launch gemv:\n",
            "        threadgroups (ceil_div(N, A * B * C), 1, 1)\n",
            "        threads_per_threadgroup (32, 1, 1)\n",
        ));
        assert_eq!(rest.len(), 1 + 1 + 2 + 4 + 3);
        assert!(rest.iter().all(|assignment| assignment[0] == 1 || assignment[1] == 5));
    }

    /// The declaration's own walk of V4.1's attention_decode, which a
    /// search's domain asks what it admits from, is pruned by its
    /// restrictions: it yields exactly the assignments placing every
    /// declared one admits, reading the restrictions at exactly 2,104
    /// prefixes of the 129,024 declared, the number its deterministic walk
    /// in declaration order reads; and searched to exhaustion it places a
    /// few hundred configurations, not the declared product.
    #[test]
    fn a_search_over_v41_attention_decode_places_what_its_declaration_admits() {
        let implementation = declared(V41_ATTENTION_DECODE);
        let statics = NativeSpecialization::new();
        let seed = implementation.default_specialization_without_device(&statics).unwrap().unwrap();
        let partition = plan::partition(&implementation, &statics, &shapes(&[1])).unwrap();
        let parameters = partition
            .groups
            .iter()
            .flat_map(|group| group.parameters.clone())
            .chain(partition.boundary.clone())
            .collect::<Vec<_>>();
        assert_eq!(parameters.len(), 8);
        let (mut admitted, mut read) = (BTreeSet::new(), 0);
        implementation
            .walk_admissible_while(&statics, || { read += 1; true }, |configuration| {
                admitted.insert(parameters.iter().map(|address| address.value(configuration)).collect::<Vec<_>>());
                true
            })
            .unwrap();
        assert_eq!(admitted.len(), 28);
        assert_eq!(read, 2_104, "the declaration-order walk reads the restrictions at 2,104 prefixes");
        // Exactly what placing every declared assignment admits.
        let declared = parameters
            .iter()
            .map(|address| {
                implementation
                    .params
                    .iter()
                    .find(|parameter| plan::ParameterAddress::Entry(parameter.name.clone()) == *address)
                    .expect("an entry parameter")
                    .values
                    .clone()
            })
            .fold(vec![Vec::new()], |prefixes: Vec<Vec<u64>>, values| {
                prefixes
                    .iter()
                    .flat_map(|prefix| {
                        values.iter().map(move |value| {
                            let mut longer = prefix.clone();
                            longer.push(*value);
                            longer
                        })
                    })
                    .collect()
            });
        assert_eq!(declared.len(), 129_024);
        let placed = declared
            .into_iter()
            .filter(|assignment| {
                plan::TuningPartition::place(&implementation, &seed, &parameters, assignment)
                    .unwrap()
                    .is_some()
            })
            .collect::<BTreeSet<_>>();
        assert_eq!(admitted, placed);
        // The search to exhaustion.
        let keying = launches(&partition);
        let measurement = |specialization: &NativeSpecialization| PointMeasurement {
            key: keying.key(&implementation, vec![0], specialization),
            ..measured(1., 0.)
        };
        let domain = CountedDomain::new(Declared {
            implementation: &implementation,
            keying: &keying,
        });
        let mut search = GroupSearch::new(
            partition,
            seed.clone(),
            vec![measurement(&seed)],
            vec![1.],
            Vec::new(),
        );
        while let Some(piece) = search.plan(&domain).unwrap() {
            for challenger in piece.challengers() {
                search.record(challenger, Some(vec![measurement(challenger)]));
            }
        }
        assert!(search.exhausted());
        assert!(search.swept.len() <= 27);
        assert!(domain.placed.get() <= 1_000, "{} placed", domain.placed.get());
    }

    /// A search ends only when its domain is exhausted. The fastest
    /// configuration here differs from the defaults in two parameters, each
    /// of which changes nothing alone: no leader's neighbourhood holds it,
    /// and the search measures on through the rest of the group until it
    /// is found and everything declared is measured.
    #[test]
    fn a_search_ends_when_its_domain_is_exhausted_and_finds_what_no_neighbourhood_holds() {
        let implementation = declared(
            "    launch gemv:\n        params (A in [1, 2, 3] default 1, B in [1, 2, 3] default 1)\n        threadgroups (ceil_div(N, A * B), 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n",
        );
        let statics = NativeSpecialization::new();
        let seed = implementation.default_specialization_without_device(&statics).unwrap().unwrap();
        let partition = plan::partition(&implementation, &statics, &shapes(&[4])).unwrap();
        let keying = launches(&partition);
        let group = partition.groups[0].clone();
        let measurement = |specialization: &NativeSpecialization| PointMeasurement {
            key: keying.key(&implementation, vec![0], specialization),
            ..measured(
                if group.assignment(specialization) == [3, 3] {
                    0.5
                } else {
                    1.
                },
                0.,
            )
        };
        let domain = Declared {
            implementation: &implementation,
            keying: &keying,
        };
        let mut search = GroupSearch::new(
            partition,
            seed.clone(),
            vec![measurement(&seed)],
            vec![1.],
            Vec::new(),
        );
        assert_eq!(search.declared(), 9);
        let (mut neighbourhood, mut found) = (0, None);
        while let Some(piece) = search.plan(&domain).unwrap() {
            assert!(!search.exhausted());
            for challenger in piece.challengers() {
                if !search.resting() {
                    neighbourhood += 1;
                }
                if group.assignment(challenger) == [3, 3] {
                    found = Some(search.resting());
                }
                search.record(challenger, Some(vec![measurement(challenger)]));
            }
        }
        // The four single changes are the seed's neighbourhood; the pair
        // was reached past it.
        assert_eq!(neighbourhood, 4);
        assert_eq!(found, Some(true));
        assert!(search.exhausted());
        // Everything declared but the seed was measured.
        assert_eq!(search.swept.len() as u128, search.declared() - 1);
        let (boundary, _) = search.sweeps.keys().next().unwrap().clone();
        assert_eq!(search.sweeps[&(boundary, 0)].best, (vec![3, 3], 0.5));
    }

    /// A search whose leading boundary moves off the default goes on to its
    /// groups' sweeps and ends only when its domain is exhausted. The row
    /// band's edge is cheaper one value from the default, so that boundary
    /// leads once the bases are measured; the fastest mapping of the small
    /// launch (`T == 2`) is one no coverage of either leader holds. What
    /// was derived under the default base while it still led owes nothing:
    /// planning names a piece every time until nothing is left, and names
    /// nothing exactly when the search is exhausted.
    #[test]
    fn a_boundary_that_moves_off_the_default_still_sweeps_its_groups_to_exhaustion() {
        let implementation = declared(
            "    params (FROM in [3, 2, 5] default 3)\n    launch small when N < FROM:\n        params (A in [1, 2, 3] default 1, T in [0, 1, 2] default 0)\n        threadgroups (ceil_div(N, A + T), 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n    launch large when N >= FROM:\n        params (B in [1, 2, 3] default 1)\n        threadgroups (ceil_div(N, B), 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n",
        );
        let statics = NativeSpecialization::new();
        let seed = implementation.default_specialization_without_device(&statics).unwrap().unwrap();
        let rows = [1u64, 2, 4];
        let partition = plan::partition(&implementation, &statics, &shapes(&rows)).unwrap();
        assert_eq!(
            partition.boundary.len(),
            1,
            "FROM only moves the row band's edge"
        );
        assert_eq!(partition.groups.len(), 2);
        let keying = launches(&partition);
        let measurements = |specialization: &NativeSpecialization| {
            let from = specialization.param("FROM").unwrap();
            rows.iter()
                .map(|rows| {
                    let small = *rows < from;
                    let seconds = match (small, *rows) {
                        // The small launch's one faster mapping.
                        (true, 1 | 2) if specialization.launch_param(0, "T") == Some(2) => 0.9,
                        (true, 1 | 2) => 1.,
                        // Four rows are the large launch's.
                        (true, _) => 3.,
                        // Two rows are cheaper on the large launch.
                        (false, 2) => 0.5,
                        (false, _) => 1.,
                    };
                    PointMeasurement {
                        point: format!("m{rows}"),
                        key: keying.key(&implementation, vec![usize::from(!small)], specialization),
                        ..measured(seconds, 0.)
                    }
                })
                .collect::<Vec<_>>()
        };
        let domain = Declared {
            implementation: &implementation,
            keying: &keying,
        };
        let mut search = GroupSearch::new(
            partition,
            seed.clone(),
            measurements(&seed),
            vec![1.; rows.len()],
            Vec::new(),
        );
        let mut pieces = 0;
        while let Some(piece) = search.plan(&domain).unwrap() {
            assert!(
                !search.exhausted(),
                "a search that names a piece has work left"
            );
            pieces += 1;
            assert!(pieces < 1000, "the search names pieces without end");
            for challenger in piece.challengers() {
                search.record(challenger, Some(measurements(challenger)));
            }
        }
        assert!(
            search.exhausted(),
            "planning names nothing only at the search's end"
        );
        // The sweeps ran: the domain was asked past the bases and coverage.
        assert!(search.requests > 0);
        assert!(
            search
                .sweeps
                .values()
                .all(|sweep| sweep.exhausted && sweep.pending.is_empty())
        );
        // The boundary that leads is not the default, and under it every
        // mapping of the small launch was measured, the fastest among them.
        let moved = seed.clone().with_param("FROM", 2);
        let leading = search.partition.boundary_of(&moved);
        assert_ne!(leading, search.default_boundary);
        let small = search.partition.groups[0].clone();
        let sweep = &search.sweeps[&(leading, 0)];
        assert_eq!(sweep.best.0, [1, 2]);
        assert!(sweep.best.1 < 2.5 / 3.);
        assert_eq!(sweep.asked.len() as u128, small.declared());
        // Nothing generated is left unmeasured.
        assert!(
            search
                .generated
                .iter()
                .all(|configuration| search.swept.contains_key(configuration))
        );
    }

    #[test]
    fn unobserved_group_keeps_seed_on_equal_cost() {
        let implementation = declared(
            "    launch gemv:\n        params (P in [2, 0, 1, 3] default 2)\n        threadgroups (ceil_div(N, P + 1), 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n",
        );
        let statics = NativeSpecialization::new();
        let partition = plan::partition(&implementation, &statics, &shapes(&[4])).unwrap();
        let group = &partition.groups[0];
        let mut sweep = Sweep::new(
            group,
            vec![2],
            Configuration::of(&NativeSpecialization::new().with_launch_param(0, "P", 2)),
            1.0,
        );
        let cfg = |p: u64| Configuration::of(&NativeSpecialization::new().with_launch_param(0, "P", p));
        sweep.rank(group, vec![0], cfg(0), 1.0, 1);
        sweep.rank(group, vec![1], cfg(1), 1.0, 2);
        assert_eq!(sweep.best.0, [2]);
        sweep.rank(group, vec![3], cfg(3), 0.9, 3);
        assert_eq!(sweep.best.0, [3], "a measured improvement still wins");
        // Among equals a form's leader is the first asked for.
        assert_eq!(sweep.leaders[&group.form(&[3])].0, [3]);
        sweep.rank(group, vec![1], cfg(1), 0.9, 4);
        assert_eq!(sweep.leaders[&group.form(&[3])].0, [3]);
        assert_eq!(
            sweep.best.0,
            [1],
            "the lower assignment of equals other than the seed"
        );
    }

    #[test]
    fn reweight_during_active_sweep_rebuilds_leaders_and_redirects_exploration() {
        let implementation = declared(
            "    launch gemv:\n        params (P in [2, 1, 4, 8] default 2, Q in [1, 2] default 1)\n        threadgroups (ceil_div(N, P * Q), 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n",
        );
        let statics = NativeSpecialization::new();
        let seed = implementation
            .default_specialization_without_device(&statics)
            .unwrap()
            .unwrap();
        let rows = [1u64, 2];
        let partition = plan::partition(&implementation, &statics, &shapes(&rows)).unwrap();
        let keying = launches(&partition);
        let group = partition.groups[0].clone();
        let measure = |specialization: &NativeSpecialization| {
            let [p, q] = group.assignment(specialization).try_into().unwrap();
            let (s0, s1) = match (p, q) {
                (2, 1) => (10e-3, 10e-3), // seed
                (1, 1) => (2e-3, 50e-3),  // wins early [100, 1], loses late [1, 100]
                (1, 2) => (2e-3, 60e-3),  // neighbor of [1, 1]
                (4, 1) => (12e-3, 4e-3),  // loses early, leads late
                (4, 2) => (12e-3, 3e-3),  // neighbor of [4, 1]: 0.309 > stale 0.24, < 0.406
                (8, 1) => (15e-3, 5e-3),
                (2, 2) => (11e-3, 11e-3),
                _ => (20e-3, 20e-3),
            };
            vec![
                PointMeasurement {
                    point: "m1".into(),
                    key: keying.key(&implementation, vec![0], specialization),
                    ..measured(s0, 0.)
                },
                PointMeasurement {
                    point: "m2".into(),
                    key: keying.key(&implementation, vec![0], specialization),
                    ..measured(s1, 0.)
                },
            ]
        };
        let domain = Declared {
            implementation: &implementation,
            keying: &keying,
        };

        // Case A: Record Piece 1 (coverage) and Piece 2 ([8, 1]), then Piece 3
        // queues [1, 1]'s neighbor [1, 2] into sweep.pending; reweigh discards
        // stale pending/leaders and redirects next plan() to [4, 1]'s neighbor [4, 2].
        let mut search = GroupSearch::new(
            partition.clone(),
            seed.clone(),
            measure(&seed),
            vec![100.0, 1.0],
            Vec::new(),
        );
        let piece1 = search.plan(&domain).unwrap().unwrap();
        for c in piece1.challengers() {
            search.record(c, Some(measure(c)));
        }
        let piece2 = search.plan(&domain).unwrap().unwrap();
        assert_eq!(
            piece2.challengers().iter().map(|c| group.assignment(c)).collect::<Vec<_>>(),
            vec![vec![8, 1]]
        );
        for c in piece2.challengers() {
            search.record(c, Some(measure(c)));
        }
        let piece3 = search.plan(&domain).unwrap().unwrap();
        let piece3_assignments = piece3
            .challengers()
            .iter()
            .map(|c| group.assignment(c))
            .collect::<Vec<_>>();
        assert_eq!(piece3_assignments, vec![vec![1, 2]]);
        let key = (search.default_boundary.clone(), 0usize);
        assert_eq!(search.sweeps[&key].best.0, vec![1, 1]);

        assert!(search.reweigh(vec![1.0, 100.0]));
        assert_eq!(search.sweeps[&key].best.0, vec![4, 1]);

        let redirected = search.plan(&domain).unwrap().unwrap();
        let redirected_assignments = redirected
            .challengers()
            .iter()
            .map(|c| group.assignment(c))
            .collect::<Vec<_>>();
        assert_eq!(
            redirected_assignments,
            vec![vec![4, 2]],
            "reweight must redirect active sweep from [1, 1]'s neighbor to [4, 1]'s neighbor"
        );
        for c in redirected.challengers() {
            search.record(c, Some(measure(c)));
        }

        // Case B: Measure Piece 3 ([1, 2]) first so sweep.pending is empty with stale
        // leader [1, 1] (~0.247 in early units), then reweight before planning Piece 4;
        // [4, 2] (~0.309 in new units) must beat [4, 1] (~0.406) rather than losing to stale 0.247.
        let mut search2 = GroupSearch::new(
            partition,
            seed.clone(),
            measure(&seed),
            vec![100.0, 1.0],
            Vec::new(),
        );
        for _ in 0..3 {
            let p = search2.plan(&domain).unwrap().unwrap();
            for c in p.challengers() {
                search2.record(c, Some(measure(c)));
            }
        }
        assert!(search2.reweigh(vec![1.0, 100.0]));
        while let Some(piece) = search2.plan(&domain).unwrap() {
            for c in piece.challengers() {
                search2.record(c, Some(measure(c)));
            }
        }
        assert_eq!(search2.sweeps[&key].best.0, vec![4, 2]);
    }

    /// What a search of [`searched`] did.
    struct Searched {
        search: GroupSearch,
        /// The cheapest configuration measured, by its parameters' values
        /// in order.
        reached: Vec<u64>,
        /// How many configurations were measured before it.
        reached_after: usize,
        /// Whether each piece measured other forms' representatives.
        structural: Vec<bool>,
    }

    /// A search over `parameters` two-valued parameters, every piece
    /// measured at once at a cost that falls with each parameter of
    /// `better` a configuration has at its second value. The parameters
    /// are one launch's own, or (`whole`) those of a program formed whole,
    /// the first `forms` of them selecting forms: the same domain planned
    /// as launches formed separately and as the one group of a whole
    /// program.
    fn searched(parameters: usize, better: &[usize], whole: Option<usize>) -> Searched {
        let names = (0..parameters)
            .map(|parameter| format!("P{parameter}"))
            .collect::<Vec<_>>();
        let domains = |forms: usize| {
            names
                .iter()
                .enumerate()
                .map(|(parameter, name)| {
                    format!(
                        "{}{name} in [1, 2] default 1",
                        if parameter < forms { "form " } else { "" }
                    )
                })
                .collect::<Vec<_>>()
                .join(", ")
        };
        let product = names.join(" * ");
        let implementation = declared(&match whole {
            Some(forms) => format!(
                "    params ({})\n    launch gemv:\n        threadgroups (ceil_div(N, {product}), 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n",
                domains(forms),
            ),
            None => format!(
                "    launch gemv:\n        params ({})\n        threadgroups (ceil_div(N, {product}), 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n",
                domains(0),
            ),
        });
        assert_eq!(implementation.launch_scoped(), whole.is_none());
        let statics = NativeSpecialization::new();
        let seed = implementation.default_specialization_without_device(&statics).unwrap().unwrap();
        let (partition, keying) = match whole {
            Some(_) => {
                let (unserved, points) =
                    unserved_parameters(&implementation, &statics, &shapes(&[4])).unwrap();
                assert!(unserved.is_empty());
                let entries = implementation
                    .params
                    .iter()
                    .map(|parameter| {
                        (
                            parameter.name.clone(),
                            parameter.values.clone(),
                            parameter.form,
                        )
                    })
                    .collect::<Vec<_>>();
                (
                    plan::whole(&entries, 1, points),
                    Keying::Whole(Influence::of(&implementation)),
                )
            }
            None => {
                let partition = plan::partition(&implementation, &statics, &shapes(&[4])).unwrap();
                let keying = launches(&partition);
                (partition, keying)
            }
        };
        let addresses = partition.groups[0].parameters.clone();
        let values = |specialization: &NativeSpecialization| {
            let mut values = addresses
                .iter()
                .map(|address| match address {
                    plan::ParameterAddress::Entry(name)
                    | plan::ParameterAddress::Launch { name, .. } => (
                        name[1..].parse::<usize>().unwrap(),
                        address.value(specialization),
                    ),
                })
                .collect::<Vec<_>>();
            values.sort_unstable();
            values
                .into_iter()
                .map(|(_, value)| value)
                .collect::<Vec<_>>()
        };
        let measurement = |specialization: &NativeSpecialization| {
            let values = values(specialization);
            let off = (0..parameters)
                .filter(|parameter| (values[*parameter] == 2) != better.contains(parameter))
                .count();
            PointMeasurement {
                key: keying.key(&implementation, vec![0], specialization),
                ..measured(1. + off as f64, 0.)
            }
        };
        let reference = vec![measurement(&seed)];
        let domain = Declared {
            implementation: &implementation,
            keying: &keying,
        };
        let mut search = GroupSearch::new(
            partition,
            seed.clone(),
            reference.clone(),
            vec![1.],
            Vec::new(),
        );
        let mut best = (values(&seed), reference[0].median_seconds, 0);
        let mut structural = Vec::new();
        let mut count = 0;
        // Up to where the leaders' neighbourhoods are measured: what is
        // asked after that is the rest of the domain.
        while let Some(piece) = search.plan(&domain).unwrap().filter(|_| !search.resting()) {
            structural.push(search.structural);
            for challenger in piece.challengers() {
                count += 1;
                let measured = measurement(challenger);
                if measured.median_seconds < best.1 {
                    best = (values(challenger), measured.median_seconds, count);
                }
                search.record(challenger, Some(vec![measured]));
            }
        }
        Searched {
            search,
            reached: best.0,
            reached_after: best.2,
            structural,
        }
    }

    /// On the engine's dense output projection as it is declared, the
    /// search's first piece is the other forms' representatives, the
    /// token-packing form among them: it is reached within the first
    /// handful of configurations measured, before any row band's mapping
    /// is refined, and with a cost model in which only packing is faster
    /// it is what the sweeps rank first.
    #[test]
    fn the_dense_output_search_reaches_the_packing_form_first() {
        // The engine's kernel sources as its build loads them.
        let kernels = crate::native::engine_kernels();
        let module = seismic_native_library::load(&[kernels], seismic_std::sources())
            .unwrap_or_else(|_| panic!("the engine's kernel sources load"))
            .module;
        let entry = module
            .entries()
            .iter()
            .find(|entry| entry.name == "dense_output")
            .expect("the dense rows declare dense_output")
            .id;
        // Formed as a load forms it: bf16 rows over packed weights in
        // Metal's resident layout.
        let bindings = ElementBindings::new()
            .bind("A", seismic_lang::registry::dense(seismic_lang::types::DType::BF16))
            .bind(
                "DW",
                seismic_lang::registry::storage("q4k", seismic_lang::registry::Layout::Rows32).unwrap(),
            );
        let implementation = module
            .native_implementation(entry, BackendName::Metal)
            .unwrap()
            .at_elements(&bindings)
            .unwrap();
        let statics = NativeSpecialization::new()
            .with_static("H", 1024)
            .with_static("SN", 1)
            .with_static("IN", 0)
            .with_static("F", 4096)
            .with_static("DS", 0)
            .with_static("DB", 0);
        let implementation = implementation
            .at_device(&seismic_lang::device::BackendFloor(implementation.backend));
        assert_eq!(
            implementation
                .default_specialization(&statics)
                .unwrap()
                .param("PACK"),
            Some(1),
            "Metal dense_output defaults to PACK = 1 when tensor_ops == 0"
        );
        // Start from the reference specialization (PACK = 0) so GroupSearch's
        // first structural piece reaches the packing form (PACK = 1).
        let seed = implementation.reference_specialization(&statics).unwrap();
        let rows = [1u64, 8, 128];
        let shapes = rows
            .iter()
            .map(|rows| PointShape {
                label: format!("m{rows}"),
                dimensions: BTreeMap::from([("M".into(), *rows), ("O".into(), *rows)]),
            })
            .collect::<Vec<_>>();
        let partition = Rc::new(plan::partition(&implementation, &statics, &shapes).unwrap());
        // The launches a configuration runs at a point, and a time there
        // that only the packing form improves, at prefill rows.
        let measurement = |specialization: &NativeSpecialization| {
            shapes
                .iter()
                .map(|shape| {
                    let working = (0..implementation.launches.len())
                        .filter(|&ordinal| {
                            implementation.launches[ordinal]
                                .when
                                .as_ref()
                                .is_none_or(|when| {
                                    when.holds(
                                        &|name| {
                                            shape
                                                .dimensions
                                                .get(name)
                                                .copied()
                                                .or_else(|| statics.static_value(name))
                                        },
                                        &|name| {
                                            specialization
                                                .launch_param(ordinal, name)
                                                .or_else(|| specialization.param(name))
                                        },
                                    )
                                    .unwrap()
                                })
                        })
                        .collect::<Vec<_>>();
                    let packed =
                        shape.dimensions["O"] > 64 && specialization.param("PACK") == Some(1);
                    PointMeasurement {
                        point: shape.label.clone(),
                        key: launch_key(
                            &implementation,
                            &partition.boundary,
                            working,
                            specialization,
                        ),
                        ..measured(if packed { 0.5 } else { 1. }, 0.)
                    }
                })
                .collect::<Vec<_>>()
        };
        let reference = measurement(&seed);
        let keying = launches(&partition);
        let domain = Declared {
            implementation: &implementation,
            keying: &keying,
        };
        let mut run = GroupSearch::new(
            (*partition).clone(),
            seed.clone(),
            reference.clone(),
            vec![1.; rows.len()],
            Vec::new(),
        );
        let Some(Piece::Whole(first)) = run.plan(&domain).unwrap() else {
            panic!("the first piece is whole configurations");
        };
        assert!(run.structural, "the first piece is the other forms'");
        // Forms: TALL, INT8, PACK, RESIDUE, MATRIX_FROM (three non-default
        // values), SMALL, STAGE, and TILED (two non-default values), each at
        // its other values that the declaration's restrictions admit.
        assert!(first.len() <= 10, "{}", first.len());
        let packing = first
            .iter()
            .find(|form| form.param("PACK") == Some(1))
            .expect("the packing form is among the first measured");
        // Each differs from the defaults in its form, and in what that
        // form's restrictions couple to it alone.
        assert!(first.iter().all(|form| {
            ["TALL", "INT8", "PACK", "RESIDUE", "MATRIX_FROM", "SMALL", "STAGE", "TILED"]
                .iter()
                .filter(|name| form.param(name) != seed.param(name))
                .count()
                >= 1
        }));
        for form in &first {
            run.record(form, Some(measurement(form)));
        }
        // What follows is refinement, and it starts from the packing form.
        let next = run.plan(&domain).unwrap();
        assert!(!run.structural);
        assert!(next.is_some());
        let weighing = Weighing {
            weights: run.weights.clone(),
        };
        let cheapest = run
            .swept
            .iter()
            .filter_map(|(configuration, measured)| {
                Some((
                    configuration,
                    weighing.cost(measured.as_ref()?, &reference).total(),
                ))
            })
            .min_by(|left, right| left.1.total_cmp(&right.1))
            .unwrap()
            .0;
        assert_eq!(*cheapest, Configuration::of(packing));
    }

    /// A group of 2^20 assignments is searched as a group of 2^10 is: what
    /// planning asks for and holds follows what is measured, and the search
    /// still reaches the configuration known to be better, seven parameters
    /// from the defaults.
    #[test]
    fn a_group_of_a_million_assignments_is_searched_by_what_is_measured() {
        let better = [0, 3, 6, 9];
        let expected = |parameters: usize| {
            (0..parameters)
                .map(|parameter| if better.contains(&parameter) { 2 } else { 1 })
                .collect::<Vec<u64>>()
        };
        // The same domain as one launch's own parameters and as a program
        // formed whole: one order searches both.
        for whole in [None, Some(0)] {
            let small = searched(10, &better, whole);
            let began = Instant::now();
            let large = searched(20, &better, whole);
            let elapsed = began.elapsed();
            assert_eq!(large.reached, expected(20), "{whole:?}");
            assert_eq!(small.reached, expected(10), "{whole:?}");
            let (small, large) = (small.search, large.search);
            // Everything the leaders' neighbourhoods asked for was measured,
            // and nothing else exists but the first of the rest, asked for
            // and awaiting measurement.
            let awaiting = |search: &GroupSearch| {
                search
                    .sweeps
                    .values()
                    .map(|sweep| sweep.pending.len())
                    .sum::<usize>()
            };
            assert_eq!(large.generated.len(), large.swept.len() + awaiting(&large));
            // Each step downhill asks one leader for its neighbours, one
            // per parameter: the search is linear in the parameters, where
            // the group's assignments are exponential in them.
            let steps = better.len() + 1;
            assert!(large.swept.len() <= steps * 20, "{}", large.swept.len());
            assert!(small.swept.len() <= steps * 10, "{}", small.swept.len());
            assert!(
                large.swept.len() <= 2 * small.swept.len() + 20,
                "{} against {}",
                large.swept.len(),
                small.swept.len()
            );
            // A search that produced the group's assignments would hold a
            // million of them; this one ends in the time of its
            // measurements.
            assert!(elapsed < Duration::from_secs(20), "{elapsed:?}");
        }
    }

    /// A program formed whole whose first six parameters select forms: the
    /// other forms one form parameter from the defaults are its first
    /// piece, six of them and not the sixty-three there are; a form two
    /// form parameters away is reached from the form between; and the
    /// configuration known to be better, two forms and two other
    /// parameters from the defaults, is reached while the forms within as
    /// many steps are being asked for, of a domain of 2^20.
    #[test]
    fn a_whole_program_measures_other_forms_first_and_reaches_further_forms_from_their_leaders() {
        let better = [0, 3, 6, 9];
        let forms = 6;
        let began = Instant::now();
        let searched = searched(20, &better, Some(forms));
        assert!(
            began.elapsed() < Duration::from_secs(60),
            "{:?}",
            began.elapsed()
        );
        assert_eq!(
            searched.reached,
            (0..20)
                .map(|parameter| if better.contains(&parameter) { 2 } else { 1 })
                .collect::<Vec<u64>>()
        );
        // The first piece is the other forms' representatives, and no
        // later one is.
        assert!(searched.structural[0]);
        assert!(
            searched.structural[1..]
                .iter()
                .all(|structural| !structural)
        );
        let search = &searched.search;
        let group = &search.partition.groups[0];
        let seed = group.assignment(&search.seed);
        assert_eq!(group.form_starts(&seed).count(), forms);
        // A leader is asked for the forms one form parameter from its own
        // and its neighbours, one per parameter; each of the better
        // configuration's four steps from the defaults is a round, and a
        // round's leaders are at most the forms there are.
        let rounds = better.len();
        assert!(
            searched.reached_after <= rounds * (1 << forms) * 20,
            "{}",
            searched.reached_after
        );
        // Nothing exists but what was measured and the first of the rest,
        // asked for and awaiting measurement.
        let awaiting = search
            .sweeps
            .values()
            .map(|sweep| sweep.pending.len())
            .sum::<usize>();
        assert_eq!(search.generated.len(), search.swept.len() + awaiting);
    }

    /// A unit's ledger over a canonical kernel that is formed and never
    /// run, with its validator: what a unit's record is made from.
    struct Recorded {
        ledger: Ledger,
        validator: Validator,
        unit: Unit,
        default: NativeSpecialization,
        canonical: Vec<PointMeasurement>,
    }

    /// A measurement at `points` points shaped as the engine's units
    /// record theirs: eight keyed parameter values and three samples a
    /// point. `median(point)` is its time there, and it runs the work
    /// keyed `key(point)`.
    fn timed(
        points: usize,
        key: impl Fn(usize) -> u64,
        median: impl Fn(usize) -> f64,
    ) -> Vec<PointMeasurement> {
        (0..points)
            .map(|point| PointMeasurement {
                point: format!("m{point}"),
                key: LaunchKey {
                    launches: vec![0, 1],
                    values: (0..8)
                        .map(|value| (format!("@0:PARAMETER_{value}"), key(point)))
                        .collect(),
                },
                median_seconds: median(point),
                deviation_seconds: median(point) / 100.,
                samples: vec![median(point); 3],
                repetitions: 16,
                rotation_bytes: 1 << 20,
            })
            .collect()
    }

    impl Recorded {
        /// Record challenger `challenger`, measured at `measured`, whose
        /// rounds beside the served choice resolved nothing.
        fn challenge(
            &mut self,
            challenger: usize,
            measured: Vec<PointMeasurement>,
        ) -> Configuration {
            self.compared(challenger, measured, Tally::default())
        }

        /// Record challenger `challenger`, measured at `measured` in rounds
        /// beside the served choice that showed `evidence`.
        fn compared(
            &mut self,
            challenger: usize,
            measured: Vec<PointMeasurement>,
            evidence: Tally,
        ) -> Configuration {
            let specialization = (0..8).fold(self.default.clone(), |specialization, value| {
                specialization.with_launch_param(
                    0,
                    format!("PARAMETER_{value}"),
                    (challenger + value) as u64,
                )
            });
            let cost = Weighing {
                weights: vec![1.; self.canonical.len()],
            }
            .cost(&measured, &self.canonical);
            let configuration = Configuration::of(&specialization);
            self.ledger.record(
                specialization,
                None,
                format!("cpu;project;;challenger {challenger};{challenger:064x};toolchain"),
                None,
                measured,
                cost,
                evidence,
            );
            configuration
        }

        /// The unit's record as it stands.
        fn result(&self) -> TuningResult {
            self.unit.result(
                Records {
                    points: Vec::new(),
                    records: self.ledger.records(&self.validator),
                    served: self.ledger.served.clone(),
                    observations: self.validator.observations(),
                },
                &self.ledger.incumbent().specialization,
                TuningMethod::Census,
                TuningTime::default(),
                Vec::new(),
            )
        }
    }

    /// A CPU kernel of a one-launch entry at N = 8: its logical entry, its
    /// specialization and the kernel.
    fn project_kernel() -> (Arc<LogicalEntry>, NativeSpecialization, Arc<NativePrepared>) {
        use crate::native::cpu::CpuLaunchVariants;
        static KERNELS: CpuNativeKernels = CpuNativeKernels {
            digest: "ledger-test",
            elements: &[],
            launches: &[CpuLaunchVariants {
                kernel: "project",
                variants: &crate::native::cpu::UNRUN_VARIANTS,
            }],
        };
        let module = check_source(SourceSet::new(vec![SourceFile {
            path: "ledger.seismic".into(),
            text: "fn project[N](x: &tensor[N] f32) -> tensor[N] f32:\n    let mut y = tensor[N] f32\n    for i in 0..N:\n        y[i] = x[i]\n    return y\n\nnative project for cpu from \"project.rs\":\n    static (N)\n    launch project:\n        threadgroups (1, 1, 1)\n        threads_per_threadgroup (1, 1, 1)\n".into(),
        }]))
        .unwrap();
        let device = crate::devices::Devices::discover(&[])
            .unwrap()
            .open_backend(BackendName::Cpu)
            .unwrap();
        let entry = module.entry_named("project").unwrap();
        let default = NativeSpecialization::new().with_static("N", 8);
        let kernel = NativePrepared::prepare(
            &device,
            &module,
            entry,
            ElementBindings::new(),
            default.clone(),
            Some(&KERNELS),
        )
        .unwrap();
        let logical = Arc::new(module.entry(entry, &ElementBindings::new()).unwrap());
        (logical, default, kernel)
    }

    /// The ledger of a unit timed at `points` points, its defaults measured
    /// at one second each.
    fn recorded(points: usize) -> Recorded {
        let (logical, default, kernel) = project_kernel();
        let requirement = NumericalRequirement::BitExact;
        let validator = Validator::new(&logical, &[], &requirement, &kernel, &crate::memory::Charges::tally(&kernel.public_device));
        let canonical = timed(points, |_| 0, |_| 1.);
        let cost = Weighing {
            weights: vec![1.; points],
        }
        .cost(&canonical, &canonical);
        let settings = SearchSettings { error_rate: 0.05 };
        Recorded {
            ledger: Ledger::new(&default, kernel, canonical.clone(), cost, settings),
            validator,
            unit: Unit {
                tuning_identity: "device".into(),
                entry: "project".into(),
                backend: "cpu".into(),
                requirement,
                implementation_identity: "implementation".into(),
                parameters: Vec::new(),
            },
            default,
            canonical,
        }
    }

    /// Challengers gain on the served choice only where they differ from it:
    /// the heavy points they share with it read as noise. The challenger
    /// whose shared points happened to read dearest still leads when its own
    /// point is the fastest, and the one whose total is lowest does not.
    #[test]
    fn the_ledger_leads_with_the_challenger_gaining_most_where_they_differ() {
        let mut recorded = recorded(3);
        // Each challenger runs its own work at point 0 and the served work,
        // keyed alike, at the other two.
        let mut challenge = |id: usize, own: f64, shared: f64| {
            let measured = timed(
                3,
                |point| if point == 0 { id as u64 } else { 0 },
                |point| if point == 0 { own } else { shared },
            );
            recorded.challenge(id, measured)
        };
        let slower = challenge(1, 1.15, 0.8);
        let middling = challenge(2, 0.9, 0.9);
        let faster = challenge(3, 0.7, 1.2);
        let ledger = &recorded.ledger;
        let total = |configuration: &Configuration| ledger.contender(configuration).cost.total();
        // By total the faster challenger is the dearest of all three, and
        // the middling one the cheapest.
        assert!(total(&faster) > total(&slower));
        assert!(total(&middling) < total(&slower));
        let (nominal, gain) = ledger.nominal().expect("a challenger gains");
        assert_eq!(nominal, &faster);
        assert!((gain - 0.1).abs() < 1e-9, "{gain}");
        assert_eq!(ledger.leader(), None);
    }

    /// The ledger ranks a challenger when it is measured and ranks them
    /// all again only after a conversion: at every step its leaders are
    /// those ranking every measured challenger afresh names.
    #[test]
    fn the_ledger_ranks_a_challenger_as_it_is_measured_and_agrees_with_ranking_them_all() {
        let mut recorded = recorded(3);
        // A deterministic noise in [-0.5, 0.5].
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut noise = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f64 / (1u64 << 31) as f64 - 0.5
        };
        // What ranking every measured challenger names.
        let afresh = |ledger: &Ledger| {
            let incumbent = ledger.incumbent();
            let measured = ledger.measured_contenders().collect::<Vec<_>>();
            let verdict = |contender: &Contender| {
                ledger
                    .evidence(contender)
                    .verdict(ledger.settings.error_rate)
            };
            (
                // Resolved by its rounds beside the served choice: the one
                // gaining most.
                best_gain(
                    &incumbent.cost,
                    measured
                        .iter()
                        .filter(|(_, contender)| verdict(contender) == Some(Verdict::Leads))
                        .map(|(configuration, contender)| (*configuration, &contender.cost)),
                )
                .cloned(),
                leading(
                    &incumbent.cost,
                    measured
                        .iter()
                        .filter(|(_, contender)| verdict(contender).is_none())
                        .map(|(configuration, contender)| (*configuration, &contender.cost)),
                )
                .cloned(),
                incumbent.artifact.clone(),
            )
        };
        let agrees = |ledger: &Ledger| {
            let (leader, nominal, _) = afresh(ledger);
            assert_eq!(ledger.leader().cloned(), leader);
            assert_eq!(
                ledger.nominal().map(|(nominal, _)| nominal.clone()),
                nominal
            );
        };
        let (mut conversions, mut promotions, mut leads) = (0, 0, 0);
        for challenger in 1..=400 {
            // Each challenger shares the served work at some points and
            // reads within a few percent of the defaults at the others.
            let shared = [noise() > 0., noise() > 0.3, false];
            let medians = [0, 1, 2].map(|_| 1. + noise() * 0.12);
            let measured = timed(
                3,
                |point| if shared[point] { 0 } else { challenger as u64 },
                |point| if shared[point] { 1. } else { medians[point] },
            );
            // Its rounds: one, which resolves nothing, or now and then
            // enough ahead, or behind, to resolve.
            let rounds = match challenger % 7 {
                3 => tally(7, 0),
                5 => tally(0, 7),
                _ => tally(1, 0),
            };
            recorded.compared(challenger, measured, rounds);
            agrees(&recorded.ledger);
            leads += usize::from(recorded.ledger.nominal().is_some());
            // Every tenth piece converts the nominal leader there is, as a
            // conversion does: it is given rounds beside the served
            // choice, which resolve its lead, and it is promoted, or
            // resolve a trail.
            if challenger % 10 != 0 {
                continue;
            }
            let ledger = &mut recorded.ledger;
            let Some(leader) = ledger.nominal().map(|(leader, _)| leader.clone()) else {
                continue;
            };
            conversions += 1;
            let promoted = conversions % 2 == 1;
            let served = ledger.incumbent.clone();
            if promoted {
                promotions += 1;
                ledger.promote(leader.clone());
            } else {
                ledger.contender_mut(&leader).standing = ContenderStanding::Measured {
                    against: served,
                    evidence: tally(0, 8),
                };
            }
            ledger.rerank();
            ledger.release();
            agrees(ledger);
            if !promoted {
                assert_eq!(
                    ledger.contender(&leader).standing,
                    ContenderStanding::Trailing
                );
            }
        }
        assert!(leads > 20, "the challengers do lead: {leads}");
        assert!(
            conversions >= 3 && promotions >= 2,
            "{conversions} {promotions}"
        );
        // Changed settings rank them again.
        recorded
            .ledger
            .settings(&SearchSettings { error_rate: 0.01 });
        agrees(&recorded.ledger);
    }

    /// A launch of `parameters` parameters of `values` values each, and a
    /// search of it whose every measurement is cheaper the larger
    /// its parameter values: a search that keeps finding a better
    /// neighbour until every parameter is at its last value.
    fn climbing(
        parameters: usize,
        values: u64,
    ) -> (
        OnDevice,
        GroupSearch,
        impl Fn(&NativeImplementation, &NativeSpecialization) -> PointMeasurement,
    ) {
        let names = (0..parameters)
            .map(|parameter| format!("P{parameter}"))
            .collect::<Vec<_>>();
        let domain = (1..=values)
            .map(|value| value.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        let implementation = declared(&format!(
            "    launch gemv:\n        params ({})\n        threadgroups (ceil_div(N, {}), 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n",
            names
                .iter()
                .map(|name| format!("{name} in [{domain}] default 1"))
                .collect::<Vec<_>>()
                .join(", "),
            names.join(" * "),
        ));
        let measurement = move |implementation: &NativeImplementation,
                                specialization: &NativeSpecialization| {
            let sum = names
                .iter()
                .map(|name| specialization.launch_param(0, name).unwrap())
                .sum::<u64>();
            PointMeasurement {
                key: launch_key(implementation, &[], vec![0], specialization),
                ..measured((parameters as u64 * values + 1 - sum) as f64, 0.)
            }
        };
        let statics = NativeSpecialization::new();
        let seed = implementation.default_specialization_without_device(&statics).unwrap().unwrap();
        let partition = plan::partition(&implementation, &statics, &shapes(&[4])).unwrap();
        let reference = vec![measurement(&implementation, &seed)];
        let run = GroupSearch::new(partition, seed, reference, vec![1.], Vec::new());
        (implementation, run, measurement)
    }

    /// Plan `run`'s next piece and measure it; none when nothing is left of
    /// the leaders' neighbourhoods (what is asked after them is the rest of
    /// the domain). Returns the requests the planning made of the domain.
    fn planned_and_measured(
        implementation: &OnDevice,
        run: &mut GroupSearch,
        measurement: &impl Fn(&NativeImplementation, &NativeSpecialization) -> PointMeasurement,
    ) -> Option<usize> {
        let before = run.requests;
        let piece = run
            .plan(&Declared {
                implementation,
                keying: &Keying::Launches(Vec::new()),
            })
            .unwrap()
            .filter(|_| !run.resting())?;
        for challenger in piece.challengers() {
            run.record(
                challenger,
                Some(vec![measurement(implementation, challenger)]),
            );
        }
        Some(run.requests - before)
    }

    /// Planning a piece asks the domain for what the last piece's
    /// measurements lead to, never again for what was asked before: what
    /// one planning asks is the same after two thousand configurations
    /// measured as after two hundred, and over the whole search every
    /// assignment a leader neighbours is asked for once.
    #[test]
    fn planning_a_piece_asks_the_same_however_much_was_measured() {
        let (implementation, mut run, measurement) = climbing(12, 16);
        let mut asked = Vec::new();
        while let Some(requests) = planned_and_measured(&implementation, &mut run, &measurement) {
            asked.push((run.swept.len(), requests));
        }
        let measured = run.swept.len();
        assert!(measured > 2000, "{measured}");
        // The most one planning asked while fewer than two hundred were
        // measured, and while more than two thousand were.
        let most = |range: std::ops::Range<usize>| {
            asked
                .iter()
                .filter(|(measured, _)| range.contains(measured))
                .map(|(_, requests)| *requests)
                .max()
                .unwrap()
        };
        let (early, late) = (most(0..200), most(2000..usize::MAX));
        // A leader has at most 12 × 15 neighbours, and a planning that
        // finds everything asked measured takes up one more leader.
        assert!(
            early <= 2 * 12 * 15 && late <= 2 * 12 * 15,
            "{early} {late}"
        );
        assert!(late <= early, "{late} asked late against {early} early");
        // Each of the 12 × 15 steps uphill has one leader, asked for its
        // neighbours once.
        assert!(run.requests <= (12 * 15 + 1) * 12 * 15, "{}", run.requests);
        // Nothing exists but what was measured and the first of the rest,
        // asked for and awaiting measurement.
        let awaiting = run
            .sweeps
            .values()
            .map(|sweep| sweep.pending.len())
            .sum::<usize>();
        assert_eq!(run.generated.len(), measured + awaiting);
        // Planning again with nothing measured since asks for nothing.
        let before = run.requests;
        assert!(planned_and_measured(&implementation, &mut run, &measurement).is_none());
        assert_eq!(run.requests, before);
    }

    /// PROFILE: what the host work of a piece costs with `count`
    /// configurations measured (`cargo test --release -- --ignored
    /// profile_per_piece_host_work --nocapture`). Ranking a new challenger
    /// and planning the next piece do not follow `count`; ranking all of
    /// them again (a conversion) and the record's publication do.
    #[test]
    #[ignore]
    fn profile_per_piece_host_work() {
        let time = |work: &mut dyn FnMut()| {
            let began = Instant::now();
            for _ in 0..5 {
                work();
            }
            began.elapsed().as_secs_f64() / 5. * 1e3
        };
        for count in [200usize, 2000] {
            let mut recorded = recorded(6);
            // No challenger leads.
            for challenger in 1..=count {
                let median = 1. + challenger as f64 * 1e-6;
                recorded.challenge(challenger, timed(6, |_| challenger as u64, |_| median));
            }
            let mut next = count;
            let rank = time(&mut || {
                next += 1;
                recorded.challenge(next, timed(6, |_| next as u64, |_| 2.));
                std::hint::black_box((
                    recorded.ledger.leader().is_some(),
                    recorded.ledger.nominal().is_some(),
                ));
                recorded.ledger.release();
            });
            let rerank = time(&mut || recorded.ledger.rerank());
            let mut result = None;
            let record = time(&mut || result = Some(recorded.result()));
            let result = result.unwrap();
            let mut bytes = Vec::new();
            let serialise = time(&mut || bytes = serde_json::to_vec(&result).unwrap());
            let directory =
                std::env::temp_dir().join(format!("seismic-profile-{}", std::process::id()));
            std::fs::create_dir_all(&directory).unwrap();
            let store = time(&mut || {
                use std::io::Write;
                let temporary = directory.join(".record.tmp");
                let mut file = std::fs::File::create(&temporary).unwrap();
                file.write_all(&bytes).unwrap();
                file.sync_all().unwrap();
                std::fs::rename(&temporary, directory.join("record.json")).unwrap();
            });
            std::fs::remove_dir_all(&directory).unwrap();
            eprintln!(
                "measured {count}: per piece: rank a challenger, read the leaders, release \
                 {rank:.3} ms; per conversion: rank all again {rerank:.3} ms; per publication: \
                 record {record:.3} ms, serialise {serialise:.3} ms ({} bytes), \
                 write+fsync+rename {store:.3} ms",
                bytes.len()
            );
        }
        let (implementation, mut run, measurement) = climbing(12, 16);
        let mut reported = 0;
        loop {
            let began = Instant::now();
            let planned = planned_and_measured(&implementation, &mut run, &measurement);
            let seconds = began.elapsed().as_secs_f64() * 1e3;
            if run.swept.len() >= reported + 200 {
                reported = run.swept.len();
                eprintln!(
                    "measured {}: planning and recording a piece {seconds:.3} ms",
                    run.swept.len()
                );
            }
            if planned.is_none() {
                break;
            }
        }
    }

    fn measured(median: f64, deviation: f64) -> PointMeasurement {
        PointMeasurement {
            point: "m1".into(),
            key: LaunchKey {
                launches: vec![0],
                values: ParameterValues::new(),
            },
            median_seconds: median,
            deviation_seconds: deviation,
            samples: Vec::new(),
            repetitions: 1,
            rotation_bytes: 0,
        }
    }

    /// A short-history loser may win the declared workload at long history.
    /// Both candidates must use their actual long-history measurement.
    #[test]
    fn full_workload_keeps_a_long_history_winner() {
        let weighing = Weighing {
            weights: vec![1., 1.],
        };
        let baseline = timed(2, |_| 0, |point| [1., 16.][point]);
        let long_winner = timed(2, |_| 1, |point| [1.2, 8.][point]);
        let short_winner = timed(2, |_| 2, |point| [0.5, 20.][point]);
        let default_cost = weighing.cost(&baseline, &baseline);
        assert!(
            weighing
                .cost(&long_winner, &baseline)
                .improves_on(&default_cost)
        );
        assert!(
            !weighing
                .cost(&short_winner, &baseline)
                .improves_on(&default_cost)
        );
    }

    #[test]
    fn declaration_digest_uses_the_entry_content() {
        let source = |domain: &str| {
            format!(
                "fn scale[N](x: &tensor[N] f32) -> tensor[N] f32:\n    return to_owned(x)\n\nnative scale for metal from \"scale.metal\":\n    launch scale:\n        params (ROWS in {domain} default 1)\n        threadgroups (ceil_div(N, ROWS), 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n"
            )
        };
        let check = |path: &str, text: String| {
            seismic_lang::native_source::check_fixture(
                SourceSet::new(vec![SourceFile {
                    path: path.into(),
                    text,
                }]),
                &["ROWS"],
            )
            .unwrap()
        };
        // The same sources built in two directories are one implementation.
        let first = check("/build/one/kernels/scale.seismic", source("[1, 2]"));
        let second = check("/build/two/kernels/scale.seismic", source("[1, 2]"));
        let changed = check("/build/one/kernels/scale.seismic", source("[1, 3]"));
        assert_ne!(
            first
                .native_implementation(first.entry_named("scale").unwrap(), BackendName::Metal)
                .unwrap()
                .declared_in,
            second
                .native_implementation(second.entry_named("scale").unwrap(), BackendName::Metal)
                .unwrap()
                .declared_in
        );
        let first_entry = first.entry_named("scale").unwrap();
        let second_entry = second.entry_named("scale").unwrap();
        assert_ne!(first_entry, second_entry);
        let digest = |module: &CheckedModule, entry| {
            use sha2::Digest;
            let mut hasher = Sha256::new();
            update_declaration_digest(
                &mut hasher,
                module,
                "scale",
                module
                    .native_implementation(entry, BackendName::Metal)
                    .unwrap(),
            );
            hasher.finalize().to_vec()
        };
        assert_eq!(digest(&first, first_entry), digest(&second, second_entry));
        assert_ne!(
            digest(&first, first_entry),
            digest(&changed, changed.entry_named("scale").unwrap())
        );
        // Another entry of the module, ahead of this one in its file, is
        // not this implementation; a change to its own body is.
        let other = |body: &str| {
            check(
                "/build/one/kernels/scale.seismic",
                format!("fn other(x: f32) -> f32:\n    return {body}\n\n{}", source("[1, 2]")),
            )
        };
        let (one, two) = (other("x + 1.0"), other("x * 2.0 + 1.0"));
        let at = |module: &CheckedModule| digest(module, module.entry_named("scale").unwrap());
        assert_eq!(at(&one), at(&two));
        assert_eq!(at(&one), digest(&first, first_entry));
        let copied = check(
            "/build/one/kernels/scale.seismic",
            source("[1, 2]").replace("return to_owned(x)", "let y = to_owned(x)\n    return y"),
        );
        assert_ne!(at(&copied), digest(&first, first_entry));
    }

    #[test]
    fn kernel_declaration_digest_ignores_source_path_and_tuning_search_domains() {
        let make = |source_path: &str, top_domain: &str, launch_domain: &str, threads: u64| {
            let text = format!(
                "fn scale[N](x: &tensor[N] f32) -> tensor[N] f32:\n    return to_owned(x)\n\nnative scale for metal from \"{source_path}\":\n    params (SPLIT in {top_domain} default 1)\n    launch scale:\n        params (ROWS in {launch_domain} default 1)\n        threadgroups (ceil_div(N, ROWS), SPLIT, 1)\n        threads_per_threadgroup ({threads}, 1, 1)\n"
            );
            seismic_lang::native_source::check_fixture(
                SourceSet::new(vec![SourceFile {
                    path: "/build/one/kernels/scale.seismic".into(),
                    text,
                }]),
                &["SPLIT", "ROWS"],
            )
            .unwrap()
        };
        let digest = |module: &CheckedModule| {
            use sha2::Digest;
            let entry = module.entry_named("scale").unwrap();
            let mut hasher = Sha256::new();
            update_kernel_declaration_digest(
                &mut hasher,
                "scale",
                module.native_implementation(entry, BackendName::Metal).unwrap(),
            );
            hasher.finalize().to_vec()
        };
        let base = make("scale.metal", "[1, 2]", "[1, 2]", 32);
        let moved = make("subdir/renamed_scale.metal", "[1, 2]", "[1, 2]", 32);
        let wider_top = make("scale.metal", "[1, 2, 4]", "[1, 2]", 32);
        let wider_launch = make("scale.metal", "[1, 2]", "[1, 2, 4, 8]", 32);
        let changed_threads = make("scale.metal", "[1, 2]", "[1, 2]", 64);
        assert_eq!(digest(&base), digest(&moved), "source_path does not affect formed default program");
        assert_eq!(digest(&base), digest(&wider_top), "top-level tuning domain does not affect formed default program");
        assert_eq!(digest(&base), digest(&wider_launch), "per-launch tuning domain does not affect formed default program");
        assert_ne!(digest(&base), digest(&changed_threads), "launch geometry change must invalidate");
    }

    #[test]
    fn launch_keys_ignore_parameters_of_inactive_launches() {
        let text = "fn scale[N](x: &tensor[N] f32) -> tensor[N] f32:\n    return to_owned(x)\n\nnative scale for metal from \"scale.metal\":\n    params (SPLIT in [1, 2] default 1)\n    launch gemv when N < 16:\n        threadgroups (N, 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n    launch gemm when N >= 16:\n        threadgroups (N, 1, SPLIT)\n        threads_per_threadgroup (32, 1, 1)\n";
        let module = check_source(SourceSet::new(vec![SourceFile {
            path: "scale.seismic".into(),
            text: text.into(),
        }]))
        .unwrap();
        let implementation = module
            .native_implementation(module.entry_named("scale").unwrap(), BackendName::Metal)
            .unwrap();
        let default = implementation
            .default_specialization_without_device(&NativeSpecialization::new()).unwrap()
            .unwrap();
        let split = default.clone().with_param("SPLIT", 2);
        assert_eq!(
            launch_key(implementation, &[], vec![0], &default),
            launch_key(implementation, &[], vec![0], &split)
        );
        assert_ne!(
            launch_key(implementation, &[], vec![1], &default),
            launch_key(implementation, &[], vec![1], &split)
        );
    }

    #[test]
    fn launch_keys_ignore_cpu_workers_of_inactive_launches() {
        use seismic_lang::checked::NativeParameter;
        let text = r#"fn scale[N, RHT](x: &tensor[N] f32, rht: &host tensor[0, RHT] i32) -> tensor[N] f32:
    return to_owned(x)

native scale for cpu from "scale.rs":
    static (RHT)
    launch form:
        threadgroups (1, 1, 1)
        threads_per_threadgroup (1, 1, 1)
    launch rht when RHT != 0:
        threadgroups (1, 1, 1)
        threads_per_threadgroup (1, 1, 1)
    launch rows:
        threadgroups (N, 1, 1)
        threads_per_threadgroup (1, 1, 1)
"#;
        let module = check_source(SourceSet::new(vec![SourceFile {
            path: "scale.seismic".into(),
            text: text.into(),
        }]))
        .unwrap();
        let mut implementation = module
            .native_implementation(module.entry_named("scale").unwrap(), BackendName::Cpu)
            .unwrap()
            .clone();
        implementation
            .params
            .extend(NativeParameter::cpu_parameters(implementation.launches.len(), 8, &[]));
        let default = implementation
            .default_specialization_without_device(
                &NativeSpecialization::new().with_static("RHT", 0),
            )
            .unwrap()
            .unwrap();
        let dead_workers_moved = default.clone().with_param("cpu.workers.1", 4);
        assert_eq!(
            launch_key(&implementation, &[], vec![0, 2], &default),
            launch_key(&implementation, &[], vec![0, 2], &dead_workers_moved)
        );
        assert_ne!(
            launch_key(&implementation, &[], vec![0, 1, 2], &default),
            launch_key(&implementation, &[], vec![0, 1, 2], &dead_workers_moved)
        );
    }

    /// One parameter, `ROWS`, of two launches serving apart rows.
    const ROWS_BY_LAUNCH: &str = concat!(
        "    params (ROWS in [16, 32, 64] default 16)\n",
        "    launch gemv when N < 16:\n",
        "        threadgroups (N, 1, 1)\n",
        "        threads_per_threadgroup (ROWS, 1, 1)\n",
        "    launch gemm when N >= 16:\n",
        "        threadgroups (N, 1, 1)\n",
        "        threads_per_threadgroup (ROWS, 1, 1)\n",
    );

    /// A survey measures a point once per key, so the key must tell apart
    /// configurations that differ in a working launch's own parameters.
    #[test]
    fn a_survey_keys_a_point_by_the_launch_parameters_of_the_launches_that_work() {
        let implementation = declared(
            "    launch gemv when N < 16:\n        params (ROWS in [1, 2] default 1)\n        threadgroups (N, 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n    launch gemm when N >= 16:\n        params (TILE in [4, 8] default 4)\n        threadgroups (N, 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n",
        );
        let default = implementation
            .default_specialization_without_device(&NativeSpecialization::new()).unwrap()
            .unwrap();
        let device = crate::devices::Devices::discover(&[]).unwrap().open_backend(BackendName::Cpu).unwrap();
        let surveyor = PointSurveyor::new(&implementation, false, &crate::memory::Charges::tally(&device));
        let key = |working: Vec<usize>, specialization: &NativeSpecialization| {
            surveyor.keying.key(&implementation, working, specialization)
        };
        let rows = default.clone().with_launch_param(0, "ROWS", 2);
        assert_ne!(key(vec![0], &default), key(vec![0], &rows));
        // The other launch does not work there, so its parameter does not count.
        let tile = default.clone().with_launch_param(1, "TILE", 8);
        assert_eq!(key(vec![0], &default), key(vec![0], &tile));
        assert_ne!(key(vec![1], &default), key(vec![1], &tile));
    }

    /// A survey takes every value of an entry parameter declared before
    /// launches whose own parameters multiply, as dense_output's `PACK`
    /// before its launches' choices: each point's rows are the assignments
    /// of the parameters that decide its work, so the launches that run
    /// elsewhere never multiply them. A walk of whole configurations varies
    /// the first-declared parameter slowest and, over four launches of 512
    /// choices each, never moved it off its default.
    #[test]
    fn a_survey_takes_every_value_of_an_entry_parameter_declared_before_the_launches() {
        let values = "[1, 2, 3, 4, 5, 6, 7, 8] default 1";
        let launch = |name: &str, when: &str| {
            format!(
                "    launch {name} when {when}:\n        params (A in {values}, B in {values}, C in {values})\n        \
                 threadgroups (N, A, B * (PACK + 1))\n        threads_per_threadgroup (C, 1, 1)\n"
            )
        };
        let body = format!(
            "    params (PACK in [0, 1] default 0)\n{}{}{}{}",
            launch("first", "N < 4"),
            launch("second", "N >= 4 and N < 8"),
            launch("third", "N >= 8 and N < 16"),
            launch("fourth", "N >= 16"),
        );
        let implementation = declared(&body);
        let statics = NativeSpecialization::new();
        let default = implementation
            .device_independent()
            .unwrap()
            .default_specialization(&statics)
            .unwrap();
        let domain = SurveyDomain::of(&implementation, &statics, &default, shapes(&[1, 4, 8, 16])).unwrap();
        let rows = domain.rows(&statics, &default).unwrap();
        for point in &rows {
            let pack = point
                .leading
                .iter()
                .position(|(launch, name)| launch.is_none() && name == "PACK")
                .expect("an entry parameter decides every point's work");
            let taken = point.rows.iter().map(|row| row.values[pack]).collect::<BTreeSet<_>>();
            assert_eq!(taken, BTreeSet::from([0, 1]));
            // Each value of `PACK` with each of the one working launch's
            // choices: the point's own assignments, not the product.
            assert_eq!(point.rows.len(), 2 * 8 * 8 * 8);
        }
    }

    /// What a search formed stays held whatever was formed after it: a
    /// variant is asked of the toolchain once, a later compile call asks
    /// only for what no held program has, and the programs leave only when
    /// they are given up.
    #[test]
    fn a_formed_variant_is_held_until_given_up_and_never_asked_for_twice() {
        let implementation = declared(ROWS_BY_LAUNCH);
        let default = implementation
            .default_specialization_without_device(&NativeSpecialization::new()).unwrap()
            .unwrap();
        let rows = |rows| default.clone().with_param("ROWS", rows);
        let mut programs = Programs::Launches(LaunchPrograms::default());
        let form = |programs: &mut Programs,
                    specializations: &[NativeSpecialization],
                    ahead: &[NativeSpecialization]| {
            let Programs::Launches(launches) = programs else {
                unreachable!()
            };
            let sources = launches.sources(&implementation, specializations, ahead);
            let asked = sources
                .iter()
                .map(|source| source.variants.len())
                .collect::<Vec<_>>();
            if !sources.is_empty() {
                launches
                    .hold(sources, Ok(HeldPrograms(Box::new(()))))
                    .unwrap();
            }
            asked
        };
        // The defaults' variant of each launch, then one more with the one
        // measured next.
        assert_eq!(form(&mut programs, &[default.clone()], &[]), [1, 1]);
        assert_eq!(form(&mut programs, &[rows(32)], &[rows(64)]), [2, 2]);
        // Everything formed is held: nothing is asked for again, whichever
        // call formed it.
        for held in [default.clone(), rows(32), rows(64)] {
            assert!(form(&mut programs, &[held], &[]).is_empty());
        }
        assert_eq!((programs.holding(), programs.formed()), (6, 6));
        // Given up, a variant is formed again when it is measured again;
        // what was formed stays counted.
        programs.clear();
        assert_eq!((programs.holding(), programs.formed()), (0, 6));
        assert_eq!(form(&mut programs, &[rows(32)], &[]), [1, 1]);
    }

    /// The canonical program's variants, or its whole program, are formed
    /// once, by grounding: the unit's programs count them from then on, no
    /// challenger's compile asks for them again, and giving up the held
    /// programs neither gives them up nor counts them as given back (its
    /// kernel holds them).
    #[test]
    fn the_canonical_programs_are_counted_once_and_never_formed_again() {
        let implementation = declared(ROWS_BY_LAUNCH);
        let default = implementation
            .default_specialization_without_device(&NativeSpecialization::new()).unwrap()
            .unwrap();
        let rows = |rows| default.clone().with_param("ROWS", rows);
        let (_, _, kernel) = project_kernel();
        let mut programs = Programs::of(true);
        programs.grounded(&implementation, &default, &kernel);
        assert_eq!((programs.holding(), programs.formed()), (0, 2));
        let Programs::Launches(launches) = &mut programs else {
            unreachable!()
        };
        // The defaults beside a challenger: only the challenger's variants.
        let sources = launches.sources(&implementation, &[default.clone(), rows(32)], &[]);
        assert_eq!(
            sources.iter().map(|source| source.variants.len()).collect::<Vec<_>>(),
            [1, 1]
        );
        launches.hold(sources, Ok(HeldPrograms(Box::new(())))).unwrap();
        assert!(launches.sources(&implementation, &[default.clone()], &[]).is_empty());
        assert_eq!((programs.holding(), programs.formed()), (2, 4));
        programs.clear();
        assert_eq!((programs.holding(), programs.formed()), (0, 4));
        let Programs::Launches(launches) = &programs else {
            unreachable!()
        };
        assert!(launches.sources(&implementation, &[default.clone()], &[]).is_empty());
        // Formed whole, the canonical program is the ground's kernel: no
        // challenger beside it compiles it again.
        let mut whole = Programs::of(false);
        whole.grounded(&implementation, &default, &kernel);
        assert_eq!((whole.holding(), whole.formed()), (0, 1));
        let formables = whole.formables(&implementation, &[default.clone(), rows(32)], &[]);
        assert!(
            matches!(formables.as_slice(), [Formable::Program(formed)] if *formed == rows(32)),
            "only the challenger is formed"
        );
        assert!(whole.formables(&implementation, &[default.clone()], &[]).is_empty());
    }

    /// A configuration's record states the formation calls made for its
    /// piece: launch variants formed together share their calls, each
    /// stating the calls' seconds and all the programs they formed; a
    /// whole program states its own call; one for which no call was made
    /// reused what was held. The calls are taken by the piece they were
    /// made for.
    #[test]
    fn a_configuration_records_the_formation_calls_made_for_its_piece() {
        let a = NativeSpecialization::new().with_param("ROWS", 16);
        let b = NativeSpecialization::new().with_param("ROWS", 32);
        let call = |formable: Formable, seconds, reused| {
            (
                formable.clone(),
                FormationRecord {
                    seconds,
                    programs: formable.programs(),
                    reused,
                },
            )
        };
        let source = |ordinal, variants: usize| plan::LaunchSource {
            ordinal,
            variants: (0..variants)
                .map(|variant| plan::LaunchVariant {
                    code: vec![variant as u64],
                    group_size: None,
                })
                .collect(),
        };
        let mut price = FormationPrice::default();
        price.calls = vec![
            call(
                Formable::Launches(vec![source(0, 3), source(1, 2)]),
                1.5,
                false,
            ),
            call(Formable::Launches(vec![source(0, 1)]), 0.25, true),
        ];
        let launches = Programs::Launches(LaunchPrograms::default());
        let shared = FormationRecord {
            seconds: 1.75,
            programs: 6,
            reused: false,
        };
        assert_eq!(
            launches.records(&mut price, &[a.clone(), b.clone()]),
            [shared, shared]
        );
        let held = FormationRecord {
            seconds: 0.,
            programs: 0,
            reused: true,
        };
        assert_eq!(launches.records(&mut price, &[a.clone()]), [held]);
        price.calls = vec![call(Formable::Program(b.clone()), 0.5, true)];
        let whole = Programs::Whole(WholePrograms::default());
        assert_eq!(
            whole.records(&mut price, &[a, b]),
            [
                held,
                FormationRecord {
                    seconds: 0.5,
                    programs: 1,
                    reused: true,
                }
            ]
        );
    }

    #[test]
    fn launch_keys_ignore_boundary_values_when_the_active_launch_is_unchanged() {
        let text = "fn scale[N](x: &tensor[N] f32) -> tensor[N] f32:\n    return to_owned(x)\n\nnative scale for metal from \"scale.metal\":\n    params (arithmetic BATCH_FROM in [5, 9] default 5)\n    launch gemv when N < BATCH_FROM:\n        threadgroups (N, 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n    launch batch when N >= BATCH_FROM:\n        threadgroups (N, 1, 1)\n        threads_per_threadgroup (32, 1, 1)\n";
        let module = check_source(SourceSet::new(vec![SourceFile {
            path: "scale.seismic".into(),
            text: text.into(),
        }]))
        .unwrap();
        let implementation = module
            .native_implementation(module.entry_named("scale").unwrap(), BackendName::Metal)
            .unwrap();
        let default = implementation
            .default_specialization_without_device(&NativeSpecialization::new()).unwrap()
            .unwrap();
        let changed = default.clone().with_param("BATCH_FROM", 9);
        let boundary = [plan::ParameterAddress::Entry("BATCH_FROM".into())];
        assert_eq!(
            launch_key(implementation, &boundary, vec![1], &default),
            launch_key(implementation, &boundary, vec![1], &changed)
        );
    }

    /// Formation cannot be interrupted, so no program starts that its price
    /// (from the formations observed for the unit) says cannot end within
    /// the budget: its work is not admitted, and the device compiles
    /// nothing for it. The same compile has the same price wherever it is
    /// quoted.
    #[cfg(target_os = "macos")]
    #[test]
    fn no_formation_starts_that_cannot_end_before_the_deadline() {
        use seismic_lang::checked::{NativeImplementation, SourceFile, SourceSet, check_source_with};
        use seismic_lang::registry::BackendName;
        let devices = crate::devices::Devices::discover(&[]).expect("device discovery");
        let Ok(metal) = devices.executor_of(BackendName::Metal) else {
            return;
        };
        // A store of its own: no program another test formed is kept.
        let store = Arc::new(crate::artifacts::ProgramStore::new(Arc::new(seismic_native_target::MemoryStore::default())));
        let options = crate::artifacts::DeviceOptions { artifacts: Some(store.clone()), ..Default::default() };
        // A device of its own: Metal's one store, host RAM, an unbounded tally.
        let tally = crate::memory::Tally::unbounded(seismic_topology::StoreIdentity::HostRam);
        let Ok(device) = devices.open_own(metal, options, vec![Arc::new(tally)]) else {
            return;
        };
        let module = Arc::new(
            check_source_with(
                SourceSet::new(vec![SourceFile {
                    path: "copy.seismic".into(),
                    text: "fn copy[N](x: &tensor[N] f32) -> tensor[N] f32:\n    return to_owned(x)\n\nnative copy for metal from \"copy.metal\":\n    launch copy:\n        threadgroups (1, 1, 1)\n        threads_per_threadgroup (1, 1, 1)\n".into(),
                }]),
                &mut |_entry: &str, _native: &NativeImplementation| {
                    Ok::<_, std::convert::Infallible>(Some("kernel void copy() {}\n".into()))
                },
            )
            .expect("copy source checks"),
        );
        let entry = module.entry_named("copy").expect("copy entry");
        let bindings = ElementBindings::default();
        let logical = Arc::new(module.entry(entry, &bindings).expect("copy entry binds"));
        let implementation = super::super::on_device(
            &device,
            module
                .native_implementation(entry, BackendName::Metal)
                .cloned()
                .expect("a Metal implementation"),
        );
        let default = implementation
            .default_specialization(&NativeSpecialization::new())
            .expect("defaults");
        let mut observed = FormationPrice::default();
        observed.observe((FormationClass::Compiled, 1), Duration::from_secs(5));
        observed.observe((FormationClass::Kept, 0), Duration::from_millis(1));
        let price = Mutex::new(observed);
        let charges = Charges::tally(&device);
        let formation = Formation {
            charges: &charges,
            module: &module,
            entry,
            logical: &logical,
            bindings: &bindings,
            cpu: None,
            implementation: &implementation,
            default: &default,
            served: &[],
            price: &price,
        };
        // The device's store holds no program: the toolchain compiles this
        // one.
        let program = Formable::Program(default.clone());
        assert_eq!(formation.class(&program), (FormationClass::Compiled, 1));
        let quote = formation.quote(std::slice::from_ref(&program));
        assert_eq!(quote, priced(5., 0));
        assert!(
            !quote.fits(Duration::from_secs(1), Duration::ZERO),
            "the program's work is refused before it is formed"
        );
        assert!(!quote.fits(Duration::from_secs(4), Duration::ZERO));
        assert!(quote.fits(Duration::from_secs(6), Duration::ZERO));
        // Nothing ran, so nothing was observed.
        assert_eq!(price.lock().unwrap().total(), 5.001);
        // Forming nothing compiles nothing and costs nothing.
        assert_eq!(formation.quote(&[]), Quote::default());
        assert!(formation.forming(Vec::new()).is_none());
        // A search of launches formed separately quotes the same compile
        // call from the same observations: one price per class, wherever
        // it is quoted.
        let launches = LaunchPrograms::default();
        let sources = launches.sources(&implementation, std::slice::from_ref(&default), &[]);
        assert_eq!(sources.len(), 1);
        assert_eq!(
            formation.quote(&[Formable::Launches(sources.clone())]),
            quote
        );
        assert_eq!(
            launches.sources(&implementation, &[default.clone()], &[default.clone()]),
            sources,
            "the same variants measured next add nothing to the compile"
        );
        // A piece of a program formed whole compiles its challengers'
        // programs, and they compile ahead of it on another thread, as a
        // consumer's worker runs them.
        let challengers = std::slice::from_ref(&default);
        let mut programs = Programs::Whole(WholePrograms::default());
        let ahead = programs.formables(&implementation, challengers, &[]);
        assert_eq!(ahead, [program.clone()]);
        let forming = formation.forming(ahead).expect("the piece's compile");
        let formed = std::thread::scope(|scope| scope.spawn(|| forming.run()).join())
            .expect("the compile runs to its end");
        programs
            .hold(formed, &mut price.lock().unwrap())
            .expect("the unit holds what was formed");
        // The compile was observed in the class it was priced by, and the
        // piece then forms nothing: nothing is left to compile, and
        // forming its challengers observes no formation.
        let compiled = price
            .lock()
            .unwrap()
            .of((FormationClass::Compiled, 1), &Linear::default());
        assert!(compiled.is_some_and(|mean| mean < 5.), "{compiled:?}");
        assert!(
            programs
                .formables(&implementation, challengers, &[])
                .is_empty()
        );
        assert_eq!(
            formation.quote(&programs.formables(&implementation, challengers, &[])),
            Quote::default()
        );
        let before = price.lock().unwrap().total();
        let held = programs
            .form(&formation, challengers, &[])
            .expect("the piece forms its challengers")
            .pop()
            .expect("one challenger")
            .expect("the program forms");
        assert_eq!(price.lock().unwrap().total(), before);
        assert_eq!(programs.formed(), 1);
        // Formed and held, the program is live on the device: forming it
        // again runs no compiler, and is priced by the formations that ran
        // none.
        assert_eq!(formation.class(&program), (FormationClass::Kept, 0));
        let again = formation.quote(std::slice::from_ref(&program));
        assert_eq!(
            again.priced,
            Duration::from_secs_f64(
                price
                    .lock()
                    .unwrap()
                    .of((FormationClass::Kept, 0), &Linear::default())
                    .unwrap()
            )
        );
        assert!(again.priced < Duration::from_millis(2));
        // Given up by whatever held it, as another unit whose launches
        // render the same text gives up its compiles, the program is live
        // no longer. The store keeps what its compile stored, so forming it
        // loads it and compiles nothing: it is classed so though this unit
        // formed and released nothing since it was last asked.
        drop(held);
        drop(programs);
        store.settle();
        assert_eq!(formation.class(&program), (FormationClass::Kept, 0));
    }

    /// A challenger formation is priced by the formations of its class
    /// observed. The canonical program's formation prices none; it is only
    /// an operation the load completed.
    #[test]
    fn formation_is_priced_by_the_formations_of_its_class() {
        use FormationClass::{Compiled, Kept};
        let none = Linear::default();
        let mut price = FormationPrice::default();
        price.canonical = Duration::from_millis(180);
        assert_eq!(
            price.of((Compiled, 4), &none),
            None,
            "a class never observed has no price"
        );
        assert_eq!(price.longest(), Duration::from_millis(180));
        price.observe((Compiled, 4), Duration::from_secs(1));
        price.observe((Compiled, 4), Duration::from_secs(3));
        assert_eq!(
            price.of((Kept, 0), &none),
            None,
            "a compile says nothing of a kept formation"
        );
        price.observe((Kept, 0), Duration::ZERO);
        price.observe((Kept, 0), Duration::ZERO);
        // Calls of one size: their mean, whatever is asked.
        assert_eq!(price.of((Compiled, 4), &none), Some(2.));
        assert_eq!(price.of((Compiled, 1), &none), Some(2.));
        assert_eq!(price.of((Kept, 0), &none), Some(0.));
        assert_eq!(price.longest(), Duration::from_secs(3));
        assert_eq!(price.total(), 4.18);
    }

    /// A class nothing prices is one unknown in a piece, however many of
    /// its operations the piece has: a piece of seven challengers whose
    /// admission the unit has not observed is held to the longest
    /// operation once, and starts in what is left of a budget where seven
    /// times a multi-second compile would not fit.
    #[test]
    fn an_unobserved_class_is_one_unknown_in_a_piece() {
        let mut quote = Quote::default();
        quote.add(None, 7);
        quote.add(Some(0.01), 7);
        quote.expect(None, 2.5);
        quote.add(None, 0);
        quote.expect(None, 0.);
        assert_eq!(quote, priced(0.07, 2));
        let longest = Duration::from_secs_f64(4.3);
        assert!(quote.fits(Duration::from_secs(23), longest));
        assert!(!quote.fits(Duration::from_secs(8), longest));
    }

    /// A new challenger's tests are priced in the order they are taken:
    /// witnessed first, by the unit's admissions; timed first, by each
    /// timed point's placement and, for the challengers expected to be
    /// left ahead, by the witnesses taken after rounds, a class of their
    /// own that the unit's admissions witnessed first price until one was
    /// taken.
    #[test]
    fn a_witness_after_rounds_is_priced_in_its_piece() {
        let mut admission = Admission::default();
        let mut sequence = Sequence::default();
        let placements = [Some(0.001), Some(0.002)];
        // Before either test was observed the witness is first, and its
        // class is not yet priced.
        assert_eq!(admission.quote(&sequence, &placements, 4), priced(0., 1));
        assert_eq!(admission.quote(&sequence, &placements, 0), priced(0., 0));
        // Eight challengers witnessed first at 90 ms each, none refused,
        // every one behind after rounds of 12 ms: the next are timed first.
        for _ in 0..8 {
            admission.witnessed_first.observe(0.09);
            sequence.witnessed(0.09, true);
            sequence.compared(0.012, false);
        }
        assert!(sequence.timed_first());
        assert_eq!(sequence.ahead(), 0.1);
        // Their placements are priced; their witnesses after rounds are a
        // class the unit has not observed, priced by its nearest: the
        // admissions witnessed first. Of five, half a witness is expected.
        let quote = admission.quote(&sequence, &placements, 5);
        assert_eq!(quote.unpriced, 0);
        assert!((quote.priced.as_secs_f64() - (0.015 + 0.5 * 0.09)).abs() < 1e-9);
        // One was left ahead and witnessed in 80 ms. Of five, one in ten
        // is expected ahead: half a witness.
        admission.witnessed_after.observe(0.08);
        let quote = admission.quote(&sequence, &placements, 5);
        assert_eq!(quote.unpriced, 0);
        assert!((quote.priced.as_secs_f64() - (0.015 + 0.5 * 0.08)).abs() < 1e-9);
    }

    /// A leader that reaches its conversion unwitnessed is witnessed in
    /// that session before its rounds, and the session is priced so: one
    /// admission of the witnessed-first class in place of its placements,
    /// an unknown while that class is unobserved. A witnessed leader's
    /// session is its placements and samples alone.
    #[test]
    fn a_witness_owed_at_a_conversion_is_priced_in_its_session() {
        let mut admission = Admission::default();
        let mut prices = PointPrices::default();
        prices.placement.observe(0.002);
        prices.sample.observe(0.01);
        // Two timed points; the leader runs other work than the served
        // choice at the first. One round is expected past the calibrating
        // pass and the first.
        let points = [(prices, true), (prices, false)];
        let seconds = |quote: Quote| quote.priced.as_secs_f64();
        // Witnessed: three placements, and two slots sampled twice and
        // once more.
        let witnessed = admission.conversion(&points, true, Some(1.));
        assert_eq!(witnessed.unpriced, 0);
        assert!((seconds(witnessed) - (3. * 0.002 + 4. * 0.01)).abs() < 1e-9);
        // Unwitnessed, before any challenger was witnessed first: its
        // witness is one operation of a class the unit has not observed,
        // and only the served choice's placement is priced by the point.
        let owed = admission.conversion(&points, false, Some(1.));
        assert_eq!(owed.unpriced, 1);
        assert!((seconds(owed) - (0.002 + 4. * 0.01)).abs() < 1e-9);
        // Once observed, the class prices it.
        admission.witnessed_first.observe(0.09);
        let owed = admission.conversion(&points, false, Some(1.));
        assert_eq!(owed.unpriced, 0);
        assert!((seconds(owed) - (0.09 + 0.002 + 4. * 0.01)).abs() < 1e-9);
        // The rounds of a class of session the unit has not run are an
        // unknown of their own.
        assert_eq!(admission.conversion(&points, false, None).unpriced, 1);
        assert_eq!(admission.conversion(&points, true, None).unpriced, 1);
    }

    /// A compile call costs what the call costs and what each entry it
    /// forms costs, from the most specific observations the load has: the
    /// unit's calls of two sizes; its calls of one size moved along the
    /// toolchain's line; with none of its own, the toolchain's compiles.
    #[test]
    fn a_compile_call_is_priced_by_its_call_and_its_entries() {
        use FormationClass::Compiled;
        let close = |price: Option<f64>, expected: f64| {
            assert!(
                price.is_some_and(|price| (price - expected).abs() < 1e-9),
                "{price:?}"
            );
        };
        // A toolchain whose calls cost 1 s and 0.05 s an entry (an NVRTC
        // call of 48 entries takes 3.4 s, one of 4 entries 1.2 s).
        let mut toolchain = Linear::default();
        toolchain.observe(48, 3.4);
        toolchain.observe(4, 1.2);
        toolchain.observe(20, 2.0);
        close(toolchain.price(1), 1.05);
        // A unit that has compiled nothing is priced by the toolchain's
        // compiles: its first piece is not unpriced.
        let mut unit = FormationPrice::default();
        close(unit.of((Compiled, 4), &toolchain), 1.2);
        assert_eq!(unit.of((Compiled, 4), &Linear::default()), None);
        // One call of its own, twice what the toolchain's line says of its
        // size: the unit's level, the toolchain's shape.
        unit.observe((Compiled, 20), Duration::from_secs_f64(4.0));
        close(unit.of((Compiled, 20), &toolchain), 4.0);
        close(unit.of((Compiled, 4), &toolchain), 2.4);
        // A mean over its calls would price the small call at 4 s.
        // Calls of two sizes: the unit's own line, 3 s a call and 0.05 s
        // an entry.
        unit.observe((Compiled, 40), Duration::from_secs_f64(5.0));
        close(unit.of((Compiled, 4), &toolchain), 3.2);
        close(unit.of((Compiled, 60), &toolchain), 6.0);
        // Neither term is negative: sizes whose times fall as they grow
        // are priced at their mean.
        let mut falling = Linear::default();
        falling.observe(2, 3.);
        falling.observe(8, 1.);
        close(falling.price(100), 2.);
    }

    /// Formations found kept and formations compiled, in turn, each
    /// admitted only while its price fits what remains: priced by class,
    /// the sequence ends within the budget. One mean over both, as each
    /// compile was priced before, admits a compile that runs past it.
    #[test]
    fn a_mixed_sequence_of_kept_and_compiled_formations_does_not_overrun() {
        use FormationClass::{Compiled, Kept};
        let sequence = [
            (Kept, 0.),
            (Kept, 0.),
            (Kept, 0.),
            (Compiled, 1.),
            (Compiled, 1.),
            (Kept, 0.),
            (Compiled, 1.),
            (Compiled, 1.),
            (Compiled, 1.),
            (Compiled, 1.),
        ];
        let budget = 3.5;
        // What the sequence takes when each formation is admitted on
        // `price`, and each admitted one observed by `observe`.
        fn run(
            sequence: &[(FormationClass, f64)],
            budget: f64,
            mut price: impl FnMut(FormationClass) -> Option<f64>,
            mut observe: impl FnMut(FormationClass, f64),
        ) -> f64 {
            let (mut clock, mut longest) = (0., 0f64);
            for &(class, took) in sequence {
                let mut quote = Quote::default();
                quote.add(price(class), 1);
                if quote.fits(
                    Duration::from_secs_f64((budget - clock).max(0.)),
                    Duration::from_secs_f64(longest),
                ) {
                    clock += took;
                    longest = longest.max(took);
                    observe(class, took);
                }
            }
            clock
        }
        let classed = std::cell::RefCell::new(FormationPrice::default());
        let ended = run(
            &sequence,
            budget,
            |class| classed.borrow().of((class, 1), &Linear::default()),
            |class, took| {
                classed
                    .borrow_mut()
                    .observe((class, 1), Duration::from_secs_f64(took))
            },
        );
        assert_eq!(ended, 3., "three compiles fit; the fourth is refused");
        let mixed = std::cell::RefCell::new(Observed::default());
        let ended = run(
            &sequence,
            budget,
            |_| mixed.borrow().price(),
            |_, took| mixed.borrow_mut().observe(took),
        );
        assert!(
            ended > budget,
            "one mean over both classes overruns: {ended}"
        );
    }

    #[test]
    fn group_search_does_not_explode_on_inert_axes() {
        // Two active launches in one group (coupled via shared LANES): launch 0
        // serves N == 1 (weighted 1.0), launch 1 serves N == 32 (weighted 0.0)
        // and owns 12 local parameters of 4 values each (4^12 = 16,777,216 inert
        // combinations). GroupSearch must exhaust the active subspace in
        // milliseconds without enumerating the inert Cartesian product or
        // storing inert assignments in sweep.asked.
        let inert_params = (0..12)
            .map(|i| format!("INERT_{i} in [1, 2, 4, 8] default 1"))
            .collect::<Vec<_>>()
            .join(", ");
        let inert_product = (0..12)
            .map(|i| format!("INERT_{i}"))
            .collect::<Vec<_>>()
            .join(" * ");
        let body = format!(
            "    params (LANES in [16, 32] default 32)\n\
             \x20   launch active when N <= 8:\n\
             \x20       params (ROWS in [1, 2] default 1)\n\
             \x20       threadgroups (ceil_div(N, ROWS * 32 / LANES), 1, 1)\n\
             \x20       threads_per_threadgroup (32, 1, 1)\n\
             \x20   launch untimed when N > 8:\n\
             \x20       params ({inert_params})\n\
             \x20       reads (LANES)\n\
             \x20       threadgroups (ceil_div(N, {inert_product}), 1, 1)\n\
             \x20       threads_per_threadgroup (32, 1, 1)\n"
        );
        let implementation = declared(&body);
        let statics = NativeSpecialization::new();
        let seed = implementation
            .default_specialization_without_device(&statics)
            .unwrap()
            .unwrap();
        let points = shapes(&[1, 32]);
        let partition = plan::partition(&implementation, &statics, &points).unwrap();
        assert_eq!(partition.groups.len(), 1);
        assert_eq!(partition.groups[0].declared(), 4u128 * (1u128 << 24));
        let keying = Keying::Launches(partition.boundary.clone());
        let domain = Declared {
            implementation: &implementation,
            keying: &keying,
        };
        let measure = |spec: &NativeSpecialization| {
            vec![
                PointMeasurement {
                    point: "m1".into(),
                    key: keying.key(&implementation, vec![0], spec),
                    ..measured(1.0, 0.0)
                },
                PointMeasurement {
                    point: "m32".into(),
                    key: keying.key(&implementation, vec![1], spec),
                    ..measured(1.0, 0.0)
                },
            ]
        };
        let reference = measure(&seed);
        let mut search = GroupSearch::new(
            partition,
            seed.clone(),
            reference,
            vec![1.0, 0.0],
            Vec::new(),
        );
        let mut measured_count = 0usize;
        while let Some(piece) = search.plan(&domain).unwrap() {
            let specs = match piece {
                Piece::Whole(specs) => specs,
                Piece::Sweep { ready, .. } => ready,
            };
            for spec in specs {
                search.record(&spec, Some(measure(&spec)));
                measured_count += 1;
            }
            assert!(
                measured_count <= 4,
                "only the 3 non-seed active combinations should be measured, got {measured_count}"
            );
        }
        assert!(search.exhausted());
        assert_eq!(measured_count, 3);
        let max_asked = search
            .sweeps
            .values()
            .map(|sweep| sweep.asked.len())
            .max()
            .unwrap_or(0);
        assert!(
            max_asked <= 4,
            "inert assignments must not grow sweep.asked (got {max_asked})"
        );
        assert!(
            search.requests < 500,
            "RestWalk must not enumerate inert Cartesian product (got {} requests)",
            search.requests
        );
    }
}

/// The session tuning's comparisons run, pinned on scripted work: the order
/// and size of every submission, and what each raise of the clock recorded,
/// for matched rounds (a counted session is pinned in `seismic-measure`). A
/// change to either is a change to what tuning measures.
#[cfg(test)]
mod session_golden {
    use super::*;
    use seismic_measure::{Gauge, Pending, Slot, Work};
    use std::cell::RefCell;

    /// Every submission of the scripted works, as (work, passes); a gauge is
    /// its work's number plus 100.
    type Log = Rc<RefCell<Vec<(usize, usize)>>>;

    /// Work whose pass takes `pass` seconds on a device with one clock.
    struct Scripted {
        id: usize,
        pass: f64,
        log: Log,
    }

    struct Read(f64);

    impl Pending<CallError> for Read {
        fn seconds(&self) -> Result<f64, CallError> {
            Ok(self.0)
        }
        fn wait(&self) -> Result<(), CallError> {
            Ok(())
        }
    }

    impl Gauge<CallError> for Scripted {
        fn submit(&self, passes: usize) -> Result<Box<dyn Pending<CallError>>, CallError> {
            Ok(Box::new(Work::submit(self, passes)?))
        }
    }

    impl Work for Scripted {
        type Error = CallError;
        type Pending = Read;
        type Clock = ();
        fn submit(&self, passes: usize) -> Result<Read, CallError> {
            self.log.borrow_mut().push((self.id, passes));
            Ok(Read(self.pass * passes as f64))
        }
        fn calls_per_pass(&self) -> usize {
            1
        }
        fn submit_cold(&self, passes: usize) -> Result<Read, CallError> {
            Work::submit(self, passes)
        }
        fn cold_calls_per_pass(&self) -> usize {
            1
        }
        fn clock(&self) -> Option<()> {
            Some(())
        }
        fn gauge(&self) -> Result<Box<dyn Gauge<CallError>>, CallError> {
            Ok(Box::new(Scripted {
                id: self.id + 100,
                pass: self.pass,
                log: self.log.clone(),
            }))
        }
    }

    /// What a raise recorded, without its host seconds.
    fn raises(clock: &Clock<CallError>) -> Vec<String> {
        clock
            .raises()
            .iter()
            .map(|raise| {
                format!(
                    "{:?} {} {:e} {:?} {:e} {:?}",
                    raise.outcome,
                    raise.readings,
                    raise.level,
                    raise.bound,
                    raise.first,
                    raise.sample
                )
            })
            .collect()
    }

    /// The slots of `passes`' works, a raised clock held for them, and the
    /// log of their submissions.
    fn session(passes: &[f64]) -> (Vec<Slot<Scripted>>, Arc<Clock<CallError>>, Log) {
        let log = Log::default();
        let slots = passes
            .iter()
            .enumerate()
            .map(|(id, &pass)| {
                Slot::new(Scripted {
                    id,
                    pass,
                    log: log.clone(),
                })
            })
            .collect::<Vec<_>>();
        let clock = Arc::new(Clock::new(slots[0].work(), 2e-3, 0.05).unwrap());
        warm(&clock, &slots, Deadline::default()).unwrap();
        (slots, clock, log)
    }

    /// The establishment of the gauge of work whose pass is 0.1 ms: a pass
    /// behind a lead, then stages doubling from a 2 ms reading over the
    /// seven stages a lead takes at one in twenty, then the level's
    /// readings.
    fn establishment() -> Vec<(usize, usize)> {
        let mut expected = vec![(100, 1), (100, 1)];
        for passes in [20, 40, 80, 160, 320, 640, 1280] {
            expected.extend([(100, passes); 3]);
        }
        expected.extend([(100, 20); 4]);
        expected
    }

    #[test]
    fn a_matched_session_submits_and_raises_as_recorded() {
        let (mut slots, clock, log) = session(&[1e-4, 0.99e-4]);
        let settings = SearchSettings { error_rate: 0.05 };
        let fewest = Tally::default().fewest(settings.error_rate);
        // The challenger in slot 1, beside the served choice in slot 0.
        let mut rounds = Matched {
            settings: &settings,
            partner: vec![None, Some(0)],
            ratios: vec![Vec::new(); 2],
            pairings: vec![Pairing {
                terms: vec![(1, 1.)],
                reused: 0.,
                incumbent: 1.,
                complete: true,
                evidence: Tally::default(),
                admitted: fewest,
                taken: 0,
                ahead: true,
            }],
        };
        sample(
            &mut slots,
            2e-3,
            &mut rounds,
            &mut Shuffle::default(),
            Some(&clock),
            Deadline::default(),
        )
        .unwrap_or_else(|_| panic!("scripted work does not fail"));
        let mut expected = establishment();
        // The served choice is calibrated first (a lead and a pass), and
        // the challenger inherits its repetitions, priced by its own lead.
        expected.extend([(0, 1), (0, 1), (0, 1), (0, 20), (1, 1), (1, 20)]);
        // Seven rounds in the shuffle's order, every one ahead.
        for order in [[1, 0], [0, 1], [0, 1], [1, 0], [0, 1], [1, 0]] {
            for slot in order {
                expected.extend([(slot, 1), (slot, 20)]);
            }
        }
        assert_eq!(*log.borrow(), expected);
        assert_eq!(
            raises(&clock),
            ["Established 18 2e-3 None 2e-3 Some(0.0001)"]
        );
        assert_eq!(rounds.ratios[1], [0.99e-4 / 1e-4; 7]);
        assert_eq!(
            rounds.pairings[0].evidence.verdict(0.05),
            Some(Verdict::Leads)
        );
    }

    #[test]
    fn best_for_expiry_promotes_faster_validated_contender_over_default() {
        let default_spec = NativeSpecialization::new().with_param("KSPLIT", 2);
        let nominal_spec = NativeSpecialization::new().with_param("KSPLIT", 4);
        let resolved_spec = NativeSpecialization::new().with_param("KSPLIT", 8);
        let default_cfg = Configuration::of(&default_spec);
        let nominal_cfg = Configuration::of(&nominal_spec);
        let resolved_cfg = Configuration::of(&resolved_spec);
        let settings = SearchSettings { error_rate: 0.05 };
        let cost = |ksplit: u64, value: f64| {
            Cost::new(vec![(
                LaunchKey {
                    launches: vec![0],
                    values: BTreeMap::from([("KSPLIT".to_owned(), ksplit)]),
                },
                value,
            )])
        };
        let mut ledger = Ledger {
            settings: settings.clone(),
            kernels: BTreeMap::new(),
            order: vec![default_cfg.clone()],
            entries: BTreeMap::from([(
                default_cfg.clone(),
                Entry {
                    formation: None,
                    outcome: EntryOutcome::Contender(Contender {
                        specialization: default_spec.clone(),
                        artifact: "default_art".into(),
                        launches: Vec::new(),
                        points: Vec::new(),
                        confirmed: Vec::new(),
                        cost: cost(2, 1.0),
                        standing: ContenderStanding::Served,
                    }),
                },
            )]),
            resolved: BTreeSet::new(),
            nominal: BTreeSet::new(),
            served: vec![default_cfg.clone()],
            incumbent: default_cfg.clone(),
            failed: 0,
            rescored: false,
        };
        // With only default in ledger, best_for_expiry stays on default.
        assert_eq!(
            ledger.best_for_expiry("default_art", |_| true).artifact,
            "default_art"
        );

        // Record a validated contender that nominally beats default (no Verdict::Leads yet).
        ledger.record(
            nominal_spec,
            None,
            "nominal_art".into(),
            None,
            Vec::new(),
            cost(4, 0.75),
            Tally::default(),
        );
        assert_eq!(ledger.incumbent().artifact, "default_art");
        assert_eq!(
            ledger.best_for_expiry("default_art", |_| true).artifact,
            "nominal_art",
            "expiry must promote a faster validated nominal contender over default"
        );
        assert!(ledger.nominal.iter().any(|(_, c)| *c == nominal_cfg));

        // Record a validated contender with a resolved statistical lead (Verdict::Leads).
        let mut leads = Tally::default();
        for _ in 0..leads.fewest(settings.error_rate) {
            leads.observe(-0.4);
        }
        assert_eq!(leads.verdict(settings.error_rate), Some(Verdict::Leads));
        ledger.record(
            resolved_spec,
            None,
            "resolved_art".into(),
            None,
            Vec::new(),
            cost(8, 0.60),
            leads,
        );
        assert!(ledger.resolved.iter().any(|(_, c)| *c == resolved_cfg));
        assert_eq!(
            ledger.best_for_expiry("default_art", |_| true).artifact,
            "resolved_art",
            "expiry must prefer the top statistically resolved leader over nominal"
        );
        assert_eq!(
            ledger
                .best_for_expiry("default_art", |c| c.artifact != "resolved_art")
                .artifact,
            "nominal_art",
            "expiry must skip an incompletely validated leader and promote the next validated contender"
        );
        assert_eq!(
            ledger.best_for_expiry("default_art", |_| false).artifact,
            "default_art",
            "expiry must fall back to incumbent when no challenger has complete validation evidence"
        );
        // Even if incumbent itself is a non-default contender that fails validation,
        // best_for_expiry must fall back to default_artifact rather than returning it.
        ledger.incumbent = resolved_cfg.clone();
        assert_eq!(
            ledger.best_for_expiry("default_art", |_| false).artifact,
            "default_art",
            "expiry must fall back to default_artifact when a non-default incumbent fails validation"
        );
    }

    #[test]
    fn rescoring_retained_contenders_yields_order_independent_winner_across_objective_shifts() {
        let pm = |point: &str, ksplit: u64, seconds: f64| PointMeasurement {
            point: point.to_owned(),
            key: LaunchKey {
                launches: vec![0],
                values: BTreeMap::from([("KSPLIT".to_owned(), ksplit)]),
            },
            median_seconds: seconds,
            deviation_seconds: 0.0,
            samples: vec![seconds],
            repetitions: 1,
            rotation_bytes: 0,
        };

        let make_points = |ksplit: u64, prefill_s: f64, verify_s: f64| {
            vec![pm("m512", ksplit, prefill_s), pm("m8", ksplit, verify_s)]
        };
        let canonical = make_points(2, 10.0e-3, 10.0e-3);
        let a_points = make_points(4, 2.0e-3, 15.0e-3); // faster at prefill, slower at verify
        let b_points = make_points(8, 12.0e-3, 2.0e-3); // slower at prefill, faster at verify

        let keys = canonical.iter().map(|p| p.key.clone()).collect::<Vec<_>>();
        let canonical_meds = medians(&canonical);
        let a_meds = medians(&a_points);
        let b_meds = medians(&b_points);

        let default_spec = NativeSpecialization::new().with_param("KSPLIT", 2);
        let a_spec = NativeSpecialization::new().with_param("KSPLIT", 4);
        let b_spec = NativeSpecialization::new().with_param("KSPLIT", 8);
        let default_cfg = Configuration::of(&default_spec);
        let a_cfg = Configuration::of(&a_spec);
        let b_cfg = Configuration::of(&b_spec);
        let settings = SearchSettings { error_rate: 0.05 };

        let early_weights = [100.0, 1.0]; // heavily prefill-weighted -> A wins
        let final_weights = [1.0, 100.0]; // heavily verify-weighted -> B wins

        // Scenario 1: Early objective promotes A and marks B Trailing, then objective shifts to final_weights.
        let early_ledger = |reverse_record_order: bool| {
            let mut ledger = Ledger {
                settings: settings.clone(),
                kernels: BTreeMap::new(),
                order: vec![default_cfg.clone()],
                entries: BTreeMap::from([(
                    default_cfg.clone(),
                    Entry {
                        formation: None,
                        outcome: EntryOutcome::Contender(Contender {
                            specialization: default_spec.clone(),
                            artifact: "default".into(),
                            launches: Vec::new(),
                            points: canonical.clone(),
                            confirmed: Vec::new(),
                            cost: Cost::relative(keys.clone(), &early_weights, &canonical_meds, &canonical_meds),
                            standing: ContenderStanding::Served,
                        }),
                    },
                )]),
                resolved: BTreeSet::new(),
                nominal: BTreeSet::new(),
                served: vec![default_cfg.clone()],
                incumbent: default_cfg.clone(),
                failed: 0,
                rescored: false,
            };
            let specs = if reverse_record_order {
                [(b_spec.clone(), "B", b_points.clone(), &b_meds), (a_spec.clone(), "A", a_points.clone(), &a_meds)]
            } else {
                [(a_spec.clone(), "A", a_points.clone(), &a_meds), (b_spec.clone(), "B", b_points.clone(), &b_meds)]
            };
            for (spec, art, pts, meds) in specs {
                let cost = Cost::relative(keys.clone(), &early_weights, meds, &canonical_meds);
                ledger.record(spec, None, art.into(), None, pts, cost, Tally::default());
            }
            // Promote A under early objective and mark B as Trailing.
            ledger.promote(a_cfg.clone());
            ledger.contender_mut(&b_cfg).standing = ContenderStanding::Trailing;
            ledger.rerank();
            assert_eq!(ledger.best_for_expiry("default", |_| true).artifact, "A");

            // Rescore all retained per-point measurements against final_weights.
            ledger.rescore(
                &Weighing {
                    weights: final_weights.to_vec(),
                },
                &canonical,
            );
            ledger.best_for_expiry("default", |_| true).artifact.clone()
        };

        assert_eq!(early_ledger(false), "B");
        assert_eq!(early_ledger(true), "B");

        // When final_weights instead make canonical `default` best, rescore
        // must also demote the previously served A so `default` wins.
        let mut ledger = Ledger {
            settings: settings.clone(),
            kernels: BTreeMap::new(),
            order: vec![default_cfg.clone()],
            entries: BTreeMap::from([(
                default_cfg.clone(),
                Entry {
                    formation: None,
                    outcome: EntryOutcome::Contender(Contender {
                        specialization: default_spec.clone(),
                        artifact: "default".into(),
                        launches: Vec::new(),
                        points: canonical.clone(),
                        confirmed: Vec::new(),
                        cost: Cost::relative(
                            keys.clone(),
                            &early_weights,
                            &canonical_meds,
                            &canonical_meds,
                        ),
                        standing: ContenderStanding::Served,
                    }),
                },
            )]),
            resolved: BTreeSet::new(),
            nominal: BTreeSet::new(),
            served: vec![default_cfg.clone()],
            incumbent: default_cfg.clone(),
            failed: 0,
            rescored: false,
        };
        let slow_everywhere_verify = make_points(4, 2.0e-3, 30.0e-3);
        let cost_a = Cost::relative(
            keys.clone(),
            &early_weights,
            &medians(&slow_everywhere_verify),
            &canonical_meds,
        );
        ledger.record(
            a_spec,
            None,
            "A".into(),
            None,
            slow_everywhere_verify,
            cost_a,
            Tally::default(),
        );
        ledger.promote(a_cfg);
        ledger.rescore(
            &Weighing {
                weights: final_weights.to_vec(),
            },
            &canonical,
        );
        assert_eq!(ledger.best_for_expiry("default", |_| true).artifact, "default");
    }

    #[test]
    fn rescored_expiry_preserves_shared_key_cancellation_validation_and_incumbent_ties() {
        let pm = |point: &str, launch: usize, param: &str, value: u64, seconds: f64| PointMeasurement {
            point: point.to_owned(),
            key: LaunchKey {
                launches: vec![launch],
                values: BTreeMap::from([(param.to_owned(), value)]),
            },
            median_seconds: seconds,
            deviation_seconds: 0.0,
            samples: vec![seconds],
            repetitions: 1,
            rotation_bytes: 0,
        };
        let make_points = |a: u64, b: u64, diff_s: f64, shared_s: f64| {
            vec![pm("p0", 0, "A", a, diff_s), pm("p1", 1, "B", b, shared_s)]
        };

        // Shared-key cancellation witness from search.rs:
        // incumbent differing/shared = .1000 / .90, challenger = .1005 / .50
        // with the SAME shared LaunchKey on p1 (`B = 1`).
        let canonical = make_points(1, 1, 0.1000, 0.90);
        let slower_challenger = make_points(2, 1, 0.1005, 0.50);
        let tied_challenger = make_points(0, 1, 0.1000, 0.50);
        let canonical_meds = medians(&canonical);
        let keys = canonical.iter().map(|p| p.key.clone()).collect::<Vec<_>>();

        let default_spec = NativeSpecialization::new().with_param("A", 1).with_param("B", 1);
        let slower_spec = NativeSpecialization::new().with_param("A", 2).with_param("B", 1);
        let tied_spec = NativeSpecialization::new().with_param("A", 0).with_param("B", 1);
        let default_cfg = Configuration::of(&default_spec);
        let slower_cfg = Configuration::of(&slower_spec);
        let settings = SearchSettings { error_rate: 0.05 };
        let initial_weights = [1.0, 1.0];
        let shifted_weights = [1.0, 2.0];

        let mut ledger = Ledger {
            settings: settings.clone(),
            kernels: BTreeMap::new(),
            order: vec![default_cfg.clone()],
            entries: BTreeMap::from([(
                default_cfg.clone(),
                Entry {
                    formation: None,
                    outcome: EntryOutcome::Contender(Contender {
                        specialization: default_spec.clone(),
                        artifact: "default".into(),
                        launches: Vec::new(),
                        points: canonical.clone(),
                        confirmed: Vec::new(),
                        cost: Cost::relative(keys.clone(), &initial_weights, &canonical_meds, &canonical_meds),
                        standing: ContenderStanding::Served,
                    }),
                },
            )]),
            resolved: BTreeSet::new(),
            nominal: BTreeSet::new(),
            served: vec![default_cfg.clone()],
            incumbent: default_cfg.clone(),
            failed: 0,
            rescored: false,
        };
        let slower_cost = Cost::relative(
            keys.clone(),
            &initial_weights,
            &medians(&slower_challenger),
            &canonical_meds,
        );
        ledger.record(
            slower_spec,
            None,
            "slower_shared".into(),
            None,
            slower_challenger,
            slower_cost,
            Tally::default(),
        );
        let tied_cost = Cost::relative(
            keys.clone(),
            &initial_weights,
            &medians(&tied_challenger),
            &canonical_meds,
        );
        ledger.record(
            tied_spec,
            None,
            "tied_smaller_cfg".into(),
            None,
            tied_challenger,
            tied_cost,
            Tally::default(),
        );

        ledger.rescore(&Weighing { weights: shifted_weights.to_vec() }, &canonical);
        // Raw total of slower_shared (0.1005 + 2*0.50) and tied_smaller_cfg
        // (0.1000 + 2*0.50) are both lower than default (0.1000 + 2*0.90), yet
        // shared-key cancellation and incumbent tie preservation must keep default.
        assert_eq!(ledger.best_for_expiry("default", |_| true).artifact, "default");

        // Uncertainty & validation rules on the rescored path:
        // A validated nominal contender wins when unvalidated/resolved rules permit,
        // a statistically resolved contender beats a nominal contender, a Trailing
        // contender is excluded, and unvalidated contenders fall back to default.
        let fast_nominal_spec = NativeSpecialization::new().with_param("A", 3).with_param("B", 1);
        let fast_nominal_pts = make_points(3, 1, 0.0500, 0.90);
        let fast_nominal_keys = fast_nominal_pts.iter().map(|p| p.key.clone()).collect::<Vec<_>>();
        let fast_nominal_cost = Cost::relative(
            fast_nominal_keys,
            &shifted_weights,
            &medians(&fast_nominal_pts),
            &canonical_meds,
        );
        ledger.record(
            fast_nominal_spec,
            None,
            "fast_nominal".into(),
            None,
            fast_nominal_pts,
            fast_nominal_cost,
            Tally::default(),
        );

        let resolved_spec = NativeSpecialization::new().with_param("A", 4).with_param("B", 1);
        let resolved_pts = make_points(4, 1, 0.0800, 0.90);
        let resolved_keys = resolved_pts.iter().map(|p| p.key.clone()).collect::<Vec<_>>();
        let resolved_cost = Cost::relative(
            resolved_keys,
            &shifted_weights,
            &medians(&resolved_pts),
            &canonical_meds,
        );
        let mut leads = Tally::default();
        for _ in 0..leads.fewest(settings.error_rate) {
            leads.observe(-0.2);
        }
        ledger.record(
            resolved_spec,
            None,
            "resolved".into(),
            None,
            resolved_pts,
            resolved_cost,
            leads,
        );
        assert_eq!(ledger.best_for_expiry("default", |_| true).artifact, "resolved");
        assert_eq!(
            ledger
                .best_for_expiry("default", |c| c.artifact != "resolved")
                .artifact,
            "fast_nominal"
        );
        // Trailing contenders after rescore must not be picked.
        let mut trails = Tally::default();
        for _ in 0..trails.fewest(settings.error_rate) {
            trails.observe(0.2);
        }
        ledger.contender_mut(&slower_cfg).standing = ContenderStanding::Measured {
            against: default_cfg,
            evidence: trails,
        };
        ledger.rerank();
        assert_eq!(ledger.contender(&slower_cfg).standing, ContenderStanding::Trailing);
        assert_eq!(
            ledger.best_for_expiry("default", |_| false).artifact,
            "default"
        );
    }

    #[test]
    fn a_survey_with_a_distinct_reference_records_default_and_admits_reference() {
        use crate::native::cpu::{CpuInvocation, CpuLaunchVariants, CpuVariant};
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_native_cpu::Tier;

        unsafe fn run_copy(invocation: &CpuInvocation<'_>, _: [u64; 3], _: &mut [u8]) {
            let approx = invocation.param(0);
            let src = invocation.buffer(0) as *const f32;
            let dst = invocation.buffer(1) as *mut f32;
            let offset = if approx != 0 { 0.25f32 } else { 0.0f32 };
            for i in 0..8usize {
                unsafe { dst.add(i).write(src.add(i).read() + offset) };
            }
        }

        static VARIANTS: [CpuVariant; Tier::EVERY.len()] = {
            const ENTRY: CpuVariant = CpuVariant {
                tier: Tier::X86V2,
                elements: &[],
                function: run_copy,
            };
            let mut variants = [ENTRY; Tier::EVERY.len()];
            let mut i = 0;
            while i < variants.len() {
                variants[i].tier = Tier::EVERY[i];
                i += 1;
            }
            variants
        };
        static KERNELS: CpuNativeKernels = CpuNativeKernels {
            digest: "survey-distinct-reference-test",
            elements: &[],
            launches: &[CpuLaunchVariants {
                kernel: "copy",
                variants: &VARIANTS,
            }],
        };

        struct SinglePoint {
            rotation: Vec<crate::api::kernel::EncodedArgs>,
        }
        impl super::PointSource<'static> for SinglePoint {
            fn points(&self) -> Vec<super::PointSpec> {
                vec![super::PointSpec {
                    label: "n8".into(),
                    weight: 1.0,
                    class: None,
                    cost: 1.0,
                    census: true,
                }]
            }
            fn build(&mut self, _: usize) -> Result<super::PointInputs<'static>, super::BuildError> {
                Ok(super::PointInputs {
                    rotation: self.rotation.clone(),
                    workload: super::WorkloadRotation::All,
                    initialize: None,
                    written: BTreeMap::new(),
                })
            }
        }

        let module = Arc::new(
            check_source(SourceSet::new(vec![SourceFile {
                path: "survey-distinct-reference.seismic".into(),
                text: "fn copy[N](x: &tensor[N] f32) -> tensor[N] f32:\n    let mut y = tensor[N] f32\n    for i in 0..N:\n        y[i] = x[i]\n    return y\n\nnative copy for cpu from \"copy.rs\":\n    static (N)\n    params (arithmetic APPROX in [1, 0] default 1 reference 0)\n    launch copy:\n        threadgroups (1, 1, 1)\n        threads_per_threadgroup (1, 1, 1)\n".into(),
            }]))
            .unwrap(),
        );
        let entry = module.entry_named("copy").unwrap();
        let device = crate::devices::Devices::discover(&[])
            .unwrap()
            .open_backend(BackendName::Cpu)
            .unwrap();
        let charges = crate::memory::Charges::tally(&device);
        let bytes: Vec<u8> = [1000.0f32; 8].into_iter().flat_map(f32::to_le_bytes).collect();
        let x = Arc::new(
            crate::api::tensor::TensorInner::from_host(
                &charges,
                seismic_lang::registry::dense(seismic_lang::types::DType::F32),
                &[8],
                &bytes,
            )
            .unwrap(),
        );
        let mut args = crate::api::kernel::EncodedArgs::new();
        args.push_tensor(x);
        let statics = NativeSpecialization::new().with_static("N", 8);
        let plan = super::Strategy::Survey(super::SurveyPlan {
            samples: 2,
            min_sample_seconds: 0.0001,
            domains: Default::default(),
        });

        let exact = super::tune(super::TuneRequest {
            charges: &charges,
            module: module.clone(),
            entry,
            bindings: ElementBindings::new(),
            statics: statics.clone(),
            cpu: Some(&KERNELS),
            points: &mut SinglePoint {
                rotation: vec![args.clone()],
            },
            validation: NumericalRequirement::BitExact,
            strategy: plan.clone(),
        })
        .unwrap();
        let default_tier = exact.configurations[0].configuration.params["cpu.tier"];
        let default_workers = exact.configurations[0].configuration.params["cpu.workers.0"];
        assert!(
            exact.observations.iter().any(|obs| {
                obs.key.values.get("APPROX") == Some(&1)
                    && obs.key.values.get("cpu.tier") == Some(&default_tier)
                    && obs.key.values.get("cpu.workers.0") == Some(&default_workers)
            }),
            "distinct default (APPROX=1) must be recorded in observations"
        );
        assert!(
            !exact.observations.iter().any(|obs| {
                obs.key.values.get("APPROX") == Some(&0)
                    && obs.key.values.get("cpu.tier") == Some(&default_tier)
                    && obs.key.values.get("cpu.workers.0") == Some(&default_workers)
            }),
            "reference (APPROX=0) must not be self-observed"
        );
        assert!(exact.admitted(&exact.configurations[0]).is_err());
        assert_eq!(exact.overall.specialization().params().get("APPROX"), Some(&0));
        assert_eq!(exact.admitted(&exact.configurations[1]), Ok(()));

        let lenient = super::tune(super::TuneRequest {
            charges: &charges,
            module,
            entry,
            bindings: ElementBindings::new(),
            statics,
            cpu: Some(&KERNELS),
            points: &mut SinglePoint {
                rotation: vec![args],
            },
            validation: NumericalRequirement::FidelityMargin {
                margin_bits: 0.0,
                activation: Some(seismic_lang::types::DType::F32),
                weight_noise: None,
            },
            strategy: plan,
        })
        .unwrap();
        assert!(lenient.observations.iter().any(|obs| {
            obs.key.values.get("APPROX") == Some(&1)
                && obs.key.values.get("cpu.tier") == Some(&default_tier)
                && obs.key.values.get("cpu.workers.0") == Some(&default_workers)
        }));
        assert_eq!(lenient.admitted(&lenient.configurations[0]), Ok(()));
    }
}
