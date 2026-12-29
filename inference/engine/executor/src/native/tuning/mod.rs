//! Tuning at program preparation.
//!
//! Every native entry whose implementation declares tuning parameters is
//! tuned on the opened device once for each tuning key, by a search
//! (`AttestedPrograms::search_draft`) that runs in a process of its own and
//! ends before the model is loaded. A load never searches: its one walk
//! ([`Tuner::serve`]) reads each unit's stored record and, at a unit without
//! one, stops and reports it or prepares the unit at its canonical default
//! ([`UnpreparedUnits`]). "First load" below names the search that precedes
//! it. A count walk finds the units without a stored choice. Their mandatory phase then
//! forms each one's canonical artifact, hands it to serving and publishes
//! the unit's record: from there every unit serves a legal published choice.
//! What is left of the first-load tuning budget ([`TuningSettings`]) is
//! spent on optional work by value ([`allocation`]): only work whose whole
//! price fits what remains is started, work begun runs to its end, and a
//! challenger that measured faster replaces a unit's choice only once it is
//! confirmed and covered. Time past the budget is reported, never a failure.
//! A unit builds each point's inputs only when its work reaches the point,
//! and forms only what it is about to measure. With a [`KernelCache`], every
//! unit's record is stored provisional from its mandatory phase on, replaced
//! when its served choice changes, and settled once, with everything it
//! measured, when the optional work stops, including explicit unmeasured
//! scope. A search abandoned before then (a Prepare preempted by a load,
//! a killed process) leaves no settled record: the next search of the unit
//! searches it again, and a load meets it as a unit without a record.
//! Later loads only reuse a settled record, under a key over what its
//! measurements are valid for (tuning version, tuning budget,
//! device and toolchain identity, unit, implementation digest, the
//! comparison its measurements come from and served shapes), choosing from
//! it again when their α differs. A fresh preparation ([`TuningSettings::fresh`])
//! reads no stored result and replaces them. Nothing is shipped.
//! The engine supplies what only it knows, per entry, through an
//! [`EntryTuning`] case:
//!
//! - static values from model geometry;
//! - tuning points over the shape classes the entry serves (§5.3), with
//!   weights;
//! - rotations built from real resident weights of up to
//!   [`ROTATION_LAYERS`] distinct layers, whose values a real step reads;
//!   where the device reports its last-level cache, Seismic times copies of
//!   a rotation whose bytes the cache could hold beside it, so that
//!   repeated calls stream from memory as a real step does;
//! - control tables built as the batch builder builds them
//!   ([`TuningInputs::batch`]);
//! - scratch state, KV history and routing tables owned by each case. An
//!   entry's `&mut` parameters bind [`CaseState`]s, whose complete contents are
//!   restored before each reference and validated invocation (Seismic's
//!   `TuningPoint::initialize`); real state is never bound.
//!
//! Every candidate is held to the caller's numerical profile against its
//! unit's default: each floating result and written state within α rounding
//! steps ([`NumericalProfile`]), everything else bit for bit. A unit's
//! measurements do not depend on α: a stored record is served under any
//! profile by choosing again among the choices its search served.
//!
//! Adding an entry: implement [`EntryTuning`] for a case type in the module of
//! its block family, and prepare the entry through `Specializer::tuned` at
//! its preparation call site. An entry that declares parameters but is
//! prepared through `Specializer::fixed` fails preparation with a typed error
//! naming it.
//!
//! Entries sharing element bindings, static values and model weight groups can
//! reuse matching numerical evidence; equal geometry alone never authorizes reuse.

/// Implements [`EntryTuning::tune`] and [`EntryTuning::entry`] through an
/// entry module's generated `native_tune[_with]` and
/// `native_entry[_with]`. `$this => $elements` names the case and the
/// entry's element bindings built from it.
macro_rules! generated_entry {
    ($module:ident, $this:ident => $elements:expr) => {
        #[cfg(feature = "tuning-survey")]
        fn tune(
            &self,
            charges: &seismic::Charges,
            statics: &seismic::NativeSpecialization,
            points: &mut dyn seismic::PointSource<'_, Self::Entry>,
            validation: seismic::NumericalRequirement,
            strategy: seismic::Strategy,
        ) -> Result<seismic::TuningResult, seismic::TuneError> {
            let $this = self;
            $module::native_tune_with(charges, $elements, statics, points, validation, strategy)
        }

        fn open(
            &self,
            charges: &seismic::Charges,
            statics: &seismic::NativeSpecialization,
            validation: seismic::NumericalRequirement,
        ) -> Result<Box<dyn super::EntrySearch<Self::Entry>>, seismic::TuneError> {
            let $this = self;
            Ok(Box::new($module::native_search_with(
                charges, $elements, statics, validation,
            )?))
        }

        fn digest(
            &self,
            device: &seismic::Device,
            statics: &seismic::NativeSpecialization,
        ) -> Result<String, seismic::TuneError> {
            let $this = self;
            $module::native_digest_with(device, $elements, statics)
        }

        fn entry(&self) -> seismic::BoundEntry<Self::Entry> {
            let $this = self;
            $module::native_entry_with($elements)
        }
    };
    ($module:ident) => {
        #[cfg(feature = "tuning-survey")]
        fn tune(
            &self,
            charges: &seismic::Charges,
            statics: &seismic::NativeSpecialization,
            points: &mut dyn seismic::PointSource<'_, Self::Entry>,
            validation: seismic::NumericalRequirement,
            strategy: seismic::Strategy,
        ) -> Result<seismic::TuningResult, seismic::TuneError> {
            $module::native_tune(charges, statics, points, validation, strategy)
        }

        fn open(
            &self,
            charges: &seismic::Charges,
            statics: &seismic::NativeSpecialization,
            validation: seismic::NumericalRequirement,
        ) -> Result<Box<dyn super::EntrySearch<Self::Entry>>, seismic::TuneError> {
            Ok(Box::new($module::native_search(
                charges, statics, validation,
            )?))
        }

        fn digest(
            &self,
            device: &seismic::Device,
            statics: &seismic::NativeSpecialization,
        ) -> Result<String, seismic::TuneError> {
            $module::native_digest(device, statics)
        }

        fn entry(&self) -> seismic::BoundEntry<Self::Entry> {
            $module::native_entry()
        }
    };
}

mod allocation;
pub(crate) mod attention;
pub(crate) mod cases;
pub(crate) mod general_routed;
pub(crate) mod per_layer;
pub mod pinned;
pub(crate) mod post_norm;
mod precision;
pub(crate) mod ranged;
pub(crate) mod readout;
mod record;
pub(crate) mod recurrent;
pub(crate) mod routed;
pub(crate) mod short_conv;
pub(crate) mod state_space;
pub(crate) mod streams;
#[cfg(feature = "tuning-survey")]
pub mod survey;
mod trace;
pub(crate) mod vision;
mod weights;
pub(crate) mod workload;

pub use precision::{NumericalProfile, ResolvedNumericalProfile};
#[cfg(test)]
use record::ChosenEvidence;
pub use record::Receipt;
use record::StoredChoice;
pub use trace::{TRACE_SCHEMA, TracedWork, TuningTrace};
pub use weights::{TuningWeightSource, ZeroTuningWeights};
pub(crate) use weights::{TuningWeights, decode_experts, experts_text, weight_plan};

use super::CatalogFailure;
use super::specialization::{UntunedEntries, UntunedFormation};
use crate::ModelLoadPlan;
use crate::kernel_cache::{KernelCache, TuningCacheKey};
use crate::operators::InputForm;
use crate::programs::invocation_demand::Launch;
use magnitude_batching::{ClassLimits, Demand, PackedRowTables, Row, RowHistory, Slot};
use magnitude_family_contracts::{
    InputNorm, ModelDefinition, Operator, OutputForm, ResidualForm, Sublayer, WeightKind,
    WeightScope,
};
#[cfg(feature = "tuning-survey")]
use seismic::Strategy;
use seismic::{
    BuildError, Configuration, DType, Device, Element, NativeImplementation, NativeSpecialization,
    ParameterValues, SearchSettings, SearchStop, Standing, Tensor, TensorError, TuneError,
    TuningInitializer, TuningResult, TuningTime,
};
use std::cell::Cell;
use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The row classes units are tuned at; a load's launches are represented at
/// them ([`EntryTuning::invocation_rows`]).
pub const TUNING_ROWS: [u64; 13] = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096];
/// Numerical history witnesses, supplemented by each layer's longest
/// retained history ([`with_contexts`]). Performance demand selects its
/// representatives independently in [`apply_invocation_counts`].
pub const TUNING_CONTEXTS: [u64; 5] = [0, 256, 4096, 16384, 65536];
/// Distinct layers a decode-row rotation cycles through where the model has
/// them. Decode rows stream every weight once per call; that repeated calls
/// do not find a rotation's bytes cache resident is Seismic's to ensure,
/// whatever their size, by timing copies of a rotation the cache could
/// hold beside it, where the device reports its cache. A prefill chunk
/// reuses each weight across its row tile and is compute bound, so one
/// argument set measures it.
pub const ROTATION_LAYERS: usize = 4;
/// The largest row count at which projections stream their weights (the K1
/// GEMV bound); larger counts run tiled GEMMs. Every point of at most these
/// rows is required: they are the row counts at which implementations' code
/// paths differ (the CPU projections' 4-row tiles among them), so a
/// candidate is chosen only when validated at every path it runs in
/// serving.
pub const STREAMING_ROWS: u64 = 8;

/// Version of tuning: part of every stored tuning result's key, so bumping it
/// makes every user retune every model.
///
/// Do not bump it just because tuning changed. A stored result stays valid
/// across changes to the search, its settings or the workload weights: it
/// was measured on this device for this code and comparison at these
/// shapes under this tuning budget, which the rest of the key covers. Bump
/// it only with the maintainers' approval, when tuning has improved enough
/// that retuning every model for its better performance is worth the cost,
/// or when a stored result can no longer be read.
/// 2: per-point keyed measurement and costs relative to the defaults.
/// 3: device warmed before each measured batch; a finalist whose confirmed
///    samples spread widely is excluded.
/// 4: points of one class (the same rows at different history lengths)
///    split their weight by real time.
/// 5: measure every served row class rather than folding shares into a few
///    representative rows.
/// 9: one device measurement serves duplicate point/active-set keys within a
///    factored sweep, removing noise differences between identical work.
/// 10: budgets follow the units' measured shares of step time; each form
///    parameter's values seed a start of their own.
/// 11: reserve enough of that budget to measure every admissible form start.
/// 12: workload hints may replace a form's nearest-default first measurement.
/// 13: bounded first-execution validation, complete state resets, short-history
///     coverage and 2 ms steady timing windows.
/// 14: budget and cache units distinguish model weight groups.
/// 15: batched timing without per-invocation resets, 200 us sample windows,
///     histories 0 and 256 upward, units by entry, bindings and statics,
///     validation of written state rows with one whole-state guard point.
/// 16: tuning time instead of a configuration budget (results of 15 cannot be
///     read), and keys without the search's definition.
/// 28: production fidelity uses the exact associated portable computation;
/// canonical formation is pre-clock, observations share the original minute.
/// Earlier native self-comparison results are not valid under this identity.
/// 27: complete checked numerical computations and caller-owned exact-recipe approvals
/// replace error-class widening; reference identity binds the computation and actual elements.
/// 26: numerical witnesses and performance rotations are distinct; zero-demand histories
/// remain untimed witnesses, and expired validation is not a cached rejection.
/// 25: admitted optional packets survive forecast-slice handoff under hard deadlines;
/// affine served geometry includes codec planes and invalid terminal choices cannot reopen search.
/// 23: runtime-owned admissible start portfolios are priced atomic packets;
/// service-weighted coverage continues within the same first-load minute before descent.
/// 22: incomplete required admission uses the allocated first-load slot;
/// receipt-volume assembly/publication reserves bootstrap from actual census
/// work, with every attempted execution phase charged on all outcomes.
/// 21: launch boundaries use admissible local witnesses; partial census
/// measurements retain their cost and evidence within the first-load minute.
/// 31: candidates qualify on the device against the declaration's native
/// default under the caller's comparison; no portable or host reference.
/// 20: required canonical qualification precedes optimization;
/// deadline-only optional absence retains the safe declared default.
/// 19: one first-load deadline across admission and confirmation; corrected
/// confirmation reserve, retained evidenced incumbents and dependent choices.
/// 29: selected-artifact service receipts retain actual checked invocation
/// geometry for load forecasting. Pre-schema records have a different terminal
/// identity; they are neither reinterpreted nor reopened by this load.
/// 32: a stored result of 31 can no longer be read: a measured point states
/// its invocation geometry without repeating its entry and artifact, a
/// method records no per-unit allowance, and coverage outcomes are passed
/// or failed. A unit's record is published from its mandatory phase on and
/// replaced as its first load measures and promotes.
/// 33: a stored result of 32 can no longer be read: a searched unit's
/// method is one shape, `Search { groups, candidates, complete }`, whether
/// its launches are formed separately or its program whole (it was
/// `Factored` with those fields for the one and `Search { settings, stop }`
/// for the other), and recorded settings no longer carry `improvement`,
/// `restarts` or `confirmed`. A program formed whole is searched in the
/// order of the others: other forms first, a form's leader's neighbours
/// after.
/// 35: the objective's demand is the workload's launches at every row count:
/// a third of the decode steps run at 2, 4 and 8 rows, which a result of 34
/// was searched without (it weighed every decoded token at one row).
/// 36: a searched configuration's record states how it was formed (the
/// formation calls' seconds, the programs they formed, whether any compiler
/// ran), and a piece's price includes the planning that follows it; a
/// result of 35 records neither.
/// 37: every recorded time is read at the device's sustained clock, both
/// sides of a round with the same repetitions and each sample behind a lead
/// of its own work (a result of 36 mixed readings taken at different device
/// states, whose ratios do not compare), and a challenger that is timed
/// before it is witnessed and does not stay ahead records no numerical
/// observations.
/// 38: what a search admits changed with what its pieces are quoted: a
/// promoted choice owes its serving artifact only where the store lacks
/// it, a witness after rounds not yet observed is priced by the unit's
/// admissions witnessed first, and a unit's coverage checks not yet
/// observed are one unknown. A result of 37 stopped with seconds of its
/// budget unused and left measured leads unconverted.
/// 39: a record is stored as its choice and, apart from it, its evidence
/// ([`record`]); a result of 38 is one entry holding both, which a load
/// decoded whole. And a challenger leads the served choice when the sign
/// test of its matched rounds resolves that it is faster, by however
/// little: no margin is asked of a round, of a nominal lead or of a
/// promotion, and the search's settings hold the error rate alone (a
/// result of 38 served only a challenger faster by more than 2%, and
/// recorded that margin in its settings). And a search whose leading row
/// band boundary moves off the default goes on to its groups' sweeps, and
/// is recorded complete only when its domain is exhausted (in a result of
/// 38 such a unit stopped after the new leader's coverage, its launches'
/// mappings unrefined, and was recorded as exhausted). And a unit whose
/// remaining pieces did not fit the memory room when its load's optional
/// work stopped is stored with that stop ([`SearchStop::NoRoom`]; a
/// result of 38 recorded it as expired, as if the budget had ended it).
/// 40: optional runtime work observes the original load cutoff between
/// submissions; interrupted witnesses and rounds never become rejections.
/// 41: a record is settled only when its search's optional work stopped,
/// and one published before then is stored provisional and searched again
/// (a result of 40 stored the mandatory phase's canonical default as the
/// unit's final choice, so a Prepare preempted mid-search left its units
/// untuned for good).
/// 42: a search admits a configuration whose program the store does not
/// keep without an artifact price or a cold-compile bound, since every
/// program has one owner that loads it or compiles it once (a result of 41
/// priced promoting and confirming a choice by the artifact it would
/// publish).
/// 43: a unit whose work can never start again leaves the optional work,
/// one still undiscovered leaving the objective, and the others' search
/// goes on; and a unit's challengers whose bytes it has not observed are
/// held to what its pieces' operations added beyond the inputs they kept
/// resident (a result of 42 stopped every unit's search when one unit's
/// discovery was refused for its bytes, its other units expired with one
/// candidate each, and held a unit's first challengers to its own input
/// build again: 21.66 GB for a piece needing about 2.4).
/// 44: a case's picks name the rows its index-list source holds at the
/// position its point stands for, in a plane of those rows (a result of 43
/// timed every pick as none, of a plane of no rows).
/// 45: a discovery piece is admitted at what it is ranked at, a unit's
/// later points priced from its own earlier ones and what that leaves
/// unpriced from the discovery the load has run (a result of 44 held every
/// pending piece to two or three times the longest operation any unit
/// completed, and stored the units that then left the objective with their
/// defaults alone: 18 demanded units of a DeepSeek V4.1 load on Metal,
/// attention_decode among them, behind routed_gate_up's 11.29 s build).
/// 46: mandatory canonical formation (`census`) is excluded from the optional
/// search budget, and non-compile operations (`own.pass`, `Stage::Discovery`)
/// are no longer seeded with `census`'s slowest compile duration (a result of
/// 45 starved optional search to 0 stages when mandatory NVRTC compilation on
/// mixed-quant MoE models exceeded the 60 s search budget or held pass 0 to
/// 3–4x the slowest NVRTC compile).
/// 47: single-parameter real-unit fidelity-margin admission
/// (`ε <= 2^(-1.85) * sqrt(max(b_sto, 1.660e-3))`) replaces activation-only
/// `alpha = 8.0`, admitting FP8/G3/s4 paths on coarse weights while tightening
/// fine-weight bounds (`INT8` on `BF16`, `F16` activations), so stored searches
/// run again to discover newly admissible candidates.
/// 48: invalidates poisoned `ReferenceFallback` records (and `prepared`
/// markers) written prior to #417 (`412b2d975`) when `OnDevice::with_defaults_at`
/// dropped distinct reference values on dependent launch parameters (e.g.
/// `DOWN_TALL_K` on Metal `routed_experts`), so upgrading re-tunes cleanly
/// instead of failing load against stale on-disk records.
/// 49: calibrates discovery cost pricing and accounts for search-piece cost
/// when ranking discovery against search so large cold-cache models promote
/// top-share units instead of starving in breadth-first discovery, resets
/// mandatory-census compile observations before optional search so parallel
/// shader contention cannot strand unused budget, and defaults SM120/SM121
/// stacked `nvfp4g16@mma16` routed experts to `INT8 = 0`.
pub const SEARCH_VERSION: u32 = 49;
/// The tuning budget of a served load: the time one first-load preparation
/// spends tuning, on any device.
pub const STANDARD_TUNING_BUDGET: Duration = Duration::from_secs(60);

/// What a load does when it meets a tuning unit without a stored record
/// (and without a development pin deciding it). The two are one walk that
/// differs only at that moment; a load searches under neither.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum UnpreparedUnits {
    /// Stop there, before anything of the model is placed, and report it
    /// ([`CatalogFailure::Unprepared`]): the host has the search run in a
    /// process of its own and loads again.
    Report,
    /// Prepare the unit at its canonical default and go on: the load is
    /// total.
    ServeDefaults,
}

/// How one preparation tunes, chosen by its host.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TuningSettings {
    /// The time the first-load preparation spends tuning. It is part of every
    /// stored result's key: a result searched within one budget is never
    /// read under another.
    pub budget: Duration,
    /// Search every unit again: stored tuning results are not read, and the
    /// new results replace them. Formed programs are still reused. A load
    /// never searches: one that reports units without a record reports
    /// every unit under it, and one that serves defaults ignores it.
    pub fresh: bool,
}

impl TuningSettings {
    /// What a served load tunes with.
    pub const STANDARD: Self = Self {
        budget: STANDARD_TUNING_BUDGET,
        fresh: false,
    };
}
/// The search's constants (§D2), the same for every unit on every device.
///
/// `error_rate` is how often a resolved comparison of a challenger with the
/// served choice is wrong ([`SearchSettings::error_rate`]): one in twenty of
/// the comparisons of a configuration that is not faster than the served
/// choice promote it, and one in twenty of those of a configuration that
/// is not slower drop it. No margin is asked of a challenger beyond that:
/// one that is faster by however little leads once its rounds resolve it.
/// The rate is per comparison, and only a comparison given the rounds to
/// resolve can go wrong the first way: a challenger whose first round is
/// not ahead leaves after it, so those comparisons are a load's
/// conversions (48 promotions on Metal for Qwen3.5-4B Q4 in the load
/// recorded 2026-10-10, 42 with the 2% margin that was asked before). How many
/// samples a decision takes follows from this rate and from how the rounds
/// come out, nowhere from a count: a clear difference is settled in the
/// fewest rounds there are (seven for a lead at 0.05), a slower challenger
/// leaves after one, and neither depends on the device or on the unit's
/// share (what a decision is worth is weighed where its piece is admitted,
/// by the allocator).
pub const SEARCH_SETTINGS: SearchSettings = SearchSettings { error_rate: 0.05 };

/// Minimum device time of one sample: what makes the fixed device cost of
/// a submission, which both sides of a comparison carry, a small part of
/// what is timed (device timestamps resolve microseconds). No number of
/// rounds stands in for it: rounds average a sample's noise, and this is a
/// bias every round repeats.
pub const MIN_SAMPLE_SECONDS: f64 = 0.0002;

/// One workload an entry serves: its shape and its invocation demand.
#[derive(Clone, Debug, PartialEq)]
pub struct PointShape {
    pub label: String,
    /// The point's weight in the unit's objective, once the load's graph
    /// has supplied the unit's launches ([`apply_invocation_counts`]): for
    /// each term of the load's objective, the term's weight times the
    /// term's launches at the point over the term's time at the defaults
    /// ([`Objective`]); as a case declares its points, their weights
    /// relative to each other. The unit's objective is the sum over points
    /// of this times the time measured there, so a point of no demand votes
    /// for nothing.
    pub weight: f64,
    /// The launches of each term of the load's objective at this point, by
    /// the term's index: the point's part of the term's time.
    pub terms: Vec<(usize, f64)>,
    pub rows: u64,
    /// The sequences the point's rows belong to, each with a history of its
    /// own: 1 for rows of one sequence (a prefill chunk, a drafter's
    /// verification rows), the rows themselves for a decode step of that
    /// many requests. Only a unit whose time depends on it declares points
    /// of more than one ([`apply_invocation_counts`]).
    pub sequences: u64,
    /// Visible history rows for attention points.
    pub context: Option<u64>,
    /// The row point whose history lengths this point varies: the physical
    /// region the point belongs to, which normalizes nothing of its own
    /// (`seismic::TuningPoint::class`).
    pub class: Option<String>,
}

impl PointShape {
    /// The point's cost relative to its unit's other points: its rows, and
    /// for attention each row's visible history.
    pub fn cost(&self) -> f64 {
        match self.context {
            Some(context) => (self.rows * (self.rows + context)) as f64,
            None => self.rows as f64,
        }
    }
}

/// The engine's shape bounds that decide which points exist.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TuningLimits {
    /// Rows of the largest target batch class.
    pub max_rows: u64,
    /// Rows of the largest merged-expert prompt pass (at least `max_rows`,
    /// capped at the largest tuning row class and the served context).
    pub max_pass_rows: u64,
    /// Rows of the largest launch that projects logits.
    pub max_projected_rows: u64,
    /// The served context: the longest history a row attends to.
    pub context_tokens: u64,
    /// Merged cells of the largest image class the load encodes
    /// (`magnitude_batching::image_cell_class`): 0 for a load without
    /// images.
    pub image_cells: u64,
}

impl TuningLimits {
    /// The bounds a load under `limits` tunes `definition`'s entries within.
    pub(crate) fn of(
        limits: crate::ResourceLimits,
        load: &ModelLoadPlan,
        definition: &ModelDefinition,
    ) -> Self {
        let max_rows = limits.max_launch_rows as u64;
        let max_tuning_rows = *TUNING_ROWS.last().expect("TUNING_ROWS is non-empty");
        let pass_cap = (load.pass(limits).get() as u64)
            .saturating_mul(max_rows)
            .min(max_tuning_rows);
        // Round up to the smallest tuning row class covering the served pass
        // (bounded by `pass_cap`) so non-power-of-two context limits (e.g.
        // 4052 for a 3975-token prompt + decode) still include `m4096`
        // instead of dropping back to `m2048`.
        let served_pass = pass_cap.min(definition.decoder.context_limit).max(max_rows);
        let max_pass_rows = TUNING_ROWS
            .into_iter()
            .find(|&rows| rows >= served_pass)
            .unwrap_or(max_tuning_rows)
            .min(pass_cap)
            .max(max_rows);
        Self {
            max_rows,
            max_pass_rows,
            max_projected_rows: crate::programs::graph::readout::max_projected_rows(limits) as u64,
            context_tokens: definition.decoder.context_limit,
            image_cells: magnitude_batching::image_cell_class(limits.max_image_cells)
                .map_or(0, |cells| cells as u64),
        }
    }
}

/// `case`'s implementation as `device` offers it at the case's elements
/// (`seismic::BoundEntry::offered`): the declaration preparation forms, its
/// defaults the ones a pinned unit holds to.
fn offered<T: EntryTuning>(case: &T, device: &Device) -> Result<seismic::OnDevice, String> {
    case.entry()
        .offered(device)
        .map_err(|error| error.to_string())?
        .ok_or_else(|| "the device offers no native implementation".to_owned())
}

/// Discover each unit at the points the load's objective weighs, and at an
/// empty history beside each weighted history point, the cheapest point of
/// its rows, which prices the longer ones before they are built. Complete
/// numerical scope remains independent of these performance measurements.
fn census_points(shapes: &[PointShape]) -> Vec<bool> {
    shapes
        .iter()
        .map(|shape| {
            shape.weight > 0.
                || (shape.context == Some(0)
                    && shapes.iter().any(|other| {
                        other.rows == shape.rows
                            && other.sequences == shape.sequences
                            && other.weight > 0.
                    }))
        })
        .collect()
}

fn normalized(mut points: Vec<PointShape>) -> Vec<PointShape> {
    let total = points.iter().map(|point| point.weight).sum::<f64>();
    for point in &mut points {
        point.weight /= total;
    }
    points
}

/// The declared workload and its measured baseline term times. Before
/// discovery, unnormalized demand selects points only; no candidate is
/// compared until the complete baseline supplies the normalization.
#[derive(Clone, Debug, Default)]
pub(crate) struct Objective {
    pub terms: Vec<workload::Term>,
    pub measured: Vec<f64>,
}

impl Objective {
    pub fn new(terms: Vec<workload::Term>) -> Self {
        let measured = vec![0.; terms.len()];
        Self { terms, measured }
    }

    /// What `launches` launches of term `term` at a point weigh in a unit's
    /// objective, per second they take: the term's weight over its time.
    fn weight(&self, term: usize, launches: f64) -> f64 {
        match self.measured.get(term) {
            Some(time) if *time > 0. => self.terms[term].weight * launches / time,
            _ => self.terms[term].weight * launches,
        }
    }
}

/// Retain every numerical point while replacing its performance demand with
/// the launches the load's graph supplied for the unit ([`Objective`]).
/// Launches of a row count go to the points of that row count whose
/// sequences are the most declared that the launches have; a unit that
/// declares only points of one sequence takes them all there. A launch's
/// history is divided between the two timing representatives around it in
/// proportion to its distance from each, so its time is interpolated
/// between the neighbouring measured points only, and is held to the
/// longest declared (a windowed layer reads no more).
pub(crate) fn apply_invocation_counts(
    points: &mut [PointShape],
    counts: &crate::programs::invocation_demand::InvocationCounts,
    objective: &Objective,
) {
    for point in points.iter_mut() {
        point.weight = 0.;
        point.terms.clear();
    }
    for (launch, count) in counts.launches() {
        let declared = points
            .iter()
            .filter(|point| point.rows == launch.rows)
            .map(|point| point.sequences)
            .collect::<Vec<_>>();
        let Some(sequences) = declared
            .iter()
            .copied()
            .filter(|declared| *declared <= launch.sequences)
            .max()
            .or_else(|| declared.iter().copied().min())
        else {
            continue;
        };
        let at = points
            .iter()
            .enumerate()
            .filter(|(_, point)| point.rows == launch.rows && point.sequences == sequences)
            .map(|(index, point)| (index, point.context))
            .collect::<Vec<_>>();
        let mut contexts = at
            .iter()
            .filter_map(|(index, context)| context.map(|context| (context, *index)))
            .collect::<Vec<_>>();
        contexts.sort_unstable();
        let parts = if contexts.is_empty() {
            vec![(at[0].0, 1.)]
        } else {
            let longest = contexts.last().expect("a point").0;
            // Keep all declared numerical witnesses, but time only the
            // explicit empty, workload-policy (4096, 65536), and longest
            // history representatives. Retaining 65536 prevents 256K/1M
            // context limits from discarding 65536 and interpolating
            // workload launches (which are <= 65536) onto c262144/c1048576.
            contexts.retain(|(context, _)| {
                matches!(*context, 0 | 4096 | 65536) || *context == longest
            });
            let history = launch.history.min(longest);
            let upper = contexts
                .iter()
                .position(|(context, _)| *context >= history)
                .unwrap_or(contexts.len() - 1);
            let lower = upper.saturating_sub(1);
            let (low, high) = (contexts[lower].0 as f64, contexts[upper].0 as f64);
            let high_share = if high > low {
                ((history as f64 - low) / (high - low)).clamp(0., 1.)
            } else {
                1.
            };
            if lower == upper {
                vec![(contexts[upper].1, 1.)]
            } else {
                vec![
                    (contexts[lower].1, 1. - high_share),
                    (contexts[upper].1, high_share),
                ]
            }
        };
        for (index, part) in parts {
            if part > 0. {
                let point = &mut points[index];
                point.terms.push((launch.term, count * part));
                point.weight += objective.weight(launch.term, count * part);
            }
        }
    }
}

fn row_point(rows: u64, weight: f64) -> PointShape {
    PointShape {
        label: format!("m{rows}"),
        weight,
        terms: Vec::new(),
        rows,
        sequences: 1,
        context: None,
        class: None,
    }
}

/// Where a point's histories lie ([`TuningInputs::batch`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct HistoryPlacement {
    /// Per sequence, its history's `[start, end)` row ranges in logical
    /// order.
    pub sequences: Vec<Vec<[i32; 2]>>,
    /// One past the last row any history holds.
    pub extent: u64,
}

/// Where `point`'s histories lie in layers keeping at most `window` rows
/// (the whole context without one). One sequence's history is one span, as
/// a store keeps a request that grows alone. Several sequences' lie where
/// the target's store of those layers' history domain, of `codec`, places
/// requests that arrive together ([`magnitude_state::fresh_history_ranges`]):
/// apart from one another, so a kernel form that reads its rows' histories
/// as one range is timed over what lies between them, as it is in service.
pub(crate) fn history_placement(
    model: &ModelInputs<'_>,
    codec: magnitude_state::KvCodec,
    window: Option<u64>,
    point: &PointShape,
) -> Result<HistoryPlacement, String> {
    let context = point.context.unwrap_or(0);
    let bound = |row: u64| i32::try_from(row).map_err(|_| "tuning history exceeds i32".to_owned());
    if point.sequences == 1 {
        // A history of no rows has no span.
        let history = match context {
            0 => Vec::new(),
            context => vec![[0, bound(context)?]],
        };
        return Ok(HistoryPlacement {
            sequences: vec![history],
            extent: context,
        });
    }
    let sequences = magnitude_state::fresh_history_ranges(
        history_geometry(model, codec, window)?,
        usize::try_from(point.sequences).map_err(|_| "sequences exceed usize")?,
        usize::try_from(context).map_err(|_| "context exceeds usize")?,
    )
    .into_iter()
    .map(|history| {
        history
            .into_iter()
            .map(|(start, count)| Ok([bound(start as u64)?, bound((start + count) as u64)?]))
            .collect::<Result<Vec<_>, String>>()
    })
    .collect::<Result<Vec<_>, String>>()?;
    let extent = sequences
        .iter()
        .flatten()
        .map(|range| range[1] as u64)
        .max()
        .unwrap_or(0);
    Ok(HistoryPlacement { sequences, extent })
}

/// The history rows the listing classes of a layer keeping at most
/// `window` rows (the whole context without one) hold for one request: its
/// history's most spans of whole pages, as the target's store of `codec`
/// places them (`HistoryStorePlan::launch_tiles`). A launch whose rows see
/// at most these lists the tiles they see.
pub(crate) fn request_history_rows(
    model: &ModelInputs<'_>,
    codec: magnitude_state::KvCodec,
    window: Option<u64>,
) -> Result<u64, String> {
    let geometry = history_geometry(model, codec, window)?;
    geometry
        .span_limit
        .checked_mul(geometry.page_rows)
        .map(|rows| rows as u64)
        .ok_or_else(|| "a request's history rows overflow".to_owned())
}

/// The geometry of the target's history store, of `codec`, for layers
/// keeping at most `window` rows: its Token domain without a window, else
/// the Window domain of exactly that many rows.
fn history_geometry(
    model: &ModelInputs<'_>,
    codec: magnitude_state::KvCodec,
    window: Option<u64>,
) -> Result<magnitude_state::HistoryGeometry, String> {
    let layout =
        magnitude_state::ModelStateLayout::derive(&model.definition.decoder, &[], codec, 0)?;
    let context = usize::try_from(model.limits.context_tokens).map_err(|_| "context exceeds usize")?;
    let max_advance = usize::try_from(model.limits.max_rows).map_err(|_| "rows exceed usize")?;
    let granule = crate::planning::state_granule(&layout, context, max_advance)?;
    layout
        .target_history
        .iter()
        .find(|domain| match (domain, window) {
            (magnitude_state::HistoryDomainLayout::Token { .. }, None) => true,
            (magnitude_state::HistoryDomainLayout::Window { rows, .. }, Some(window)) => {
                *rows as u64 == window
            }
            _ => false,
        })
        .ok_or("the layers' history domain is not the target's")?
        .geometry(&layout.target_history, context, max_advance, granule)
        .map_err(|error| error.to_string())
}

/// `point`, a row point of one sequence, as `sequences` sequences' rows.
pub(crate) fn across_sequences(point: &PointShape, sequences: u64) -> PointShape {
    PointShape {
        label: format!("{}s{sequences}", point.label),
        sequences,
        ..point.clone()
    }
}

/// Row points up to the engine's row bound.
pub fn row_points(limits: TuningLimits) -> Vec<PointShape> {
    served_row_points(limits, |_| true)
}

/// Every row point an entry serves up to `max_rows`. An entry whose served
/// rows all lie beyond the bound is still prepared (its graph classes do not
/// exist, but the kernel set is complete); its smallest served row count
/// stands in as the single point.
pub fn served_row_points_up_to(max_rows: u64, serves: impl Fn(u64) -> bool) -> Vec<PointShape> {
    let served = TUNING_ROWS
        .into_iter()
        .filter(|rows| serves(*rows))
        .collect::<Vec<_>>();
    let within = served
        .iter()
        .copied()
        .filter(|rows| *rows <= max_rows)
        .collect::<Vec<_>>();
    if within.is_empty() {
        return served
            .into_iter()
            .take(1)
            .map(|rows| row_point(rows, 1.0))
            .collect();
    }
    points_at(within)
}

/// Every row point an entry serves up to the row bound of `limits`.
pub fn served_row_points(limits: TuningLimits, serves: impl Fn(u64) -> bool) -> Vec<PointShape> {
    served_row_points_up_to(limits.max_rows, serves)
}

/// A point of one sequence at each of `rows`, alike in weight.
pub(crate) fn points_at(rows: impl IntoIterator<Item = u64>) -> Vec<PointShape> {
    normalized(rows.into_iter().map(|rows| row_point(rows, 1.)).collect())
}

/// The longest history the engine serves to layers keeping at most `window`
/// history rows: the window when it is shorter than the context, else the
/// context.
pub fn longest_history(limits: TuningLimits, window: Option<u64>) -> u64 {
    window.map_or(limits.context_tokens, |window| {
        window.min(limits.context_tokens)
    })
}

/// `rows` crossed with the history lengths the engine serves to layers
/// keeping at most `window` history rows (the whole context without one).
///
/// Those are [`TUNING_CONTEXTS`] below the longest and the longest itself:
/// the context, or for a layer whose window is shorter than the context
/// the window, which it sees in every prompt longer than it and never
/// exceeds. A window that holds the whole context bounds nothing.
pub fn with_contexts(
    limits: TuningLimits,
    window: Option<u64>,
    rows: Vec<PointShape>,
) -> Vec<PointShape> {
    let longest = longest_history(limits, window);
    let mut contexts = TUNING_CONTEXTS
        .into_iter()
        .filter(|context| *context <= longest)
        .collect::<Vec<_>>();
    contexts.push(longest);
    contexts.sort_unstable();
    contexts.dedup();
    normalized(
        rows.into_iter()
            .flat_map(|point| {
                contexts.iter().map(move |&context| PointShape {
                    label: format!("{}-c{context}", point.label),
                    weight: point.weight,
                    terms: Vec::new(),
                    rows: point.rows,
                    sequences: point.sequences,
                    context: Some(context),
                    class: Some(point.label.clone()),
                })
            })
            .collect(),
    )
}

/// Row points crossed with the history lengths the engine serves to layers
/// keeping the whole context.
pub fn attention_points(limits: TuningLimits) -> Vec<PointShape> {
    with_contexts(limits, None, row_points(limits))
}

/// In-place state a case lends to an entry's `&mut` parameter: the tensor,
/// the leading-axis rows the entry writes, and their initial contents. At
/// most points only those rows are restored before every reference and
/// validated invocation and observed by validation; the rest is input the
/// entry only reads. One point per unit ([`guard_point`]) restores and
/// observes the complete storage: there the rows outside the declared ones
/// must stay the default's bit for bit, so a write outside them is rejected
/// without paying for whole long histories everywhere.
pub(crate) struct CaseState {
    tensor: Tensor,
    written: Range<u64>,
    region: Tensor,
    initial: Arc<[u8]>,
    /// The complete physical storage behind `tensor`.
    backing: Tensor,
    _slab: Option<Arc<seismic::SlabTensor>>,
}

impl CaseState {
    pub fn tensor_mut(&mut self) -> &mut Tensor {
        &mut self.tensor
    }

    /// Another handle to the same storage, for a further argument set.
    pub fn share(&self) -> Self {
        Self {
            tensor: self.tensor.clone(),
            written: self.written.clone(),
            region: self.region.clone(),
            initial: self.initial.clone(),
            backing: self.backing.clone(),
            _slab: self._slab.clone(),
        }
    }

    /// Restores the written rows.
    fn restorer(&self) -> Restorer {
        let mut region = self.region.clone();
        let initial = self.initial.clone();
        Box::new(move || region.write_from_host(&initial))
    }

    /// Restores the complete storage to its contents now, before any
    /// invocation of the unit.
    fn complete_restorer(&self) -> Result<Restorer, String> {
        let mut backing = self.backing.clone();
        let initial: Arc<[u8]> = backing
            .read_to_host()
            .map_err(|error| error.to_string())?
            .into();
        Ok(Box::new(move || backing.write_from_host(&initial)))
    }
}

type Restorer = Box<dyn FnMut() -> Result<(), TensorError>>;

/// A tuning case's binding of a slab port (`&slab`) it only reads
/// ([`TuningInputs::slab_view`]).
pub(crate) struct SlabView {
    tensor: Tensor,
    /// The rows of each of its slabs, the port's `slab_rows` scalar.
    rows_per_slab: u32,
    _slab: Option<Arc<seismic::SlabTensor>>,
}

impl SlabView {
    pub fn tensor(&self) -> &Tensor {
        &self.tensor
    }

    pub fn rows_per_slab(&self) -> u32 {
        self.rows_per_slab
    }
}

/// Restores every writable state in every argument rotation of a point:
/// completely at the guard point, their written rows elsewhere.
fn initializer(
    states: Vec<&CaseState>,
    complete: bool,
) -> Result<Option<TuningInitializer<'static>>, String> {
    if states.is_empty() {
        return Ok(None);
    }
    let mut restorers = states
        .into_iter()
        .map(|state| {
            if complete {
                state.complete_restorer()
            } else {
                Ok(state.restorer())
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Some(Box::new(move || {
        restorers.iter_mut().try_for_each(|restore| restore())
    })))
}

/// One unit's tuning on the device, advanced one piece of work at a time
/// ([`seismic::NativeSearch`]). From its mandatory work on, the unit holds
/// a legal served choice and a complete record of it; every later piece is
/// optional and can only replace that choice with a better one.
pub(crate) trait EntrySearch<E: seismic::Entry> {
    /// The compile of the mandatory work, the unit's canonical program,
    /// to run on any thread; none when the unit has none to run there.
    fn grounding(
        &mut self,
        points: &mut dyn seismic::PointSource<'static, E>,
    ) -> Result<Option<seismic::Grounding>, TuneError>;
    /// The end of the mandatory work: take what the compile formed and
    /// hand the canonical program to serving.
    fn grounded(&mut self, grounded: Option<seismic::Grounded>) -> Result<(), TuneError>;
    fn plan(&mut self, plan: seismic::UnitPlan);
    /// The unit's complete record as it stands.
    fn terminal(&self) -> Result<TuningResult, TuneError>;
    fn terminal_best(&self) -> Result<TuningResult, TuneError> {
        self.terminal()
    }
    /// The next piece of optional work, priced in full; none when the unit
    /// has none left.
    fn next(&self) -> Option<seismic::Work>;
    /// The compile of the next piece, to run on any thread ahead of it;
    /// none when the piece compiles nothing ahead.
    fn forming(&self) -> Option<seismic::Forming>;
    /// Hold what the next piece's compile formed. Returns what the compile
    /// took.
    fn formed(&mut self, formed: seismic::Formed) -> Result<Duration, TuneError>;
    /// Run the next piece of work to its end.
    fn perform(
        &mut self,
        points: &mut dyn seismic::PointSource<'static, E>,
        before: Option<Instant>,
    ) -> Result<seismic::Performed, TuneError>;
    /// Give up what only running work needs: the points' built inputs,
    /// and with no work left the held programs.
    fn release(&mut self, points: &mut dyn seismic::PointSource<'static, E>);
    /// Offer the next piece with one challenger fewer; false when it has
    /// no fewer to offer.
    fn narrow(&mut self) -> bool;
    /// The allocations the unit's resident inputs bind, each its identity
    /// and bytes; none when it holds no inputs.
    fn bound(&self) -> Option<Vec<(u64, u64)>>;
    /// The bytes of the formed programs the unit's search holds.
    fn programs(&self) -> u64;
    /// Give up the formed programs the unit's search holds.
    fn give_up_programs(&mut self);
    /// The most a single piece of the unit's work has added to the bytes
    /// held; none until a piece of it has been measured.
    fn largest_footprint(&self) -> Option<u64>;
    /// The longest single operation the unit has completed.
    fn longest_operation(&self) -> Duration;
    /// What building the inputs the unit holds took.
    fn inputs_built(&self) -> seismic::Quote;
    fn service_measurements(&self) -> Vec<seismic::PointMeasurement>;
    /// Weigh the points by `weights` ([`seismic::NativeSearch::reweigh`]).
    fn reweigh(&mut self, weights: &[f64]) -> Result<bool, TuneError>;
    /// Whether the defaults are measured at every discovery point.
    fn discovered(&self) -> bool;
    fn standing(&self) -> Standing;
}

impl<E: seismic::Entry> EntrySearch<E> for seismic::NativeSearch<'static, E> {
    fn grounding(
        &mut self,
        points: &mut dyn seismic::PointSource<'static, E>,
    ) -> Result<Option<seismic::Grounding>, TuneError> {
        seismic::NativeSearch::grounding(self, points)
    }
    fn grounded(&mut self, grounded: Option<seismic::Grounded>) -> Result<(), TuneError> {
        match grounded {
            Some(grounded) => seismic::NativeSearch::grounded(self, grounded),
            None => Ok(()),
        }
    }
    fn plan(&mut self, plan: seismic::UnitPlan) {
        seismic::NativeSearch::plan(self, plan)
    }
    fn terminal(&self) -> Result<TuningResult, TuneError> {
        seismic::NativeSearch::terminal(self)
    }
    fn terminal_best(&self) -> Result<TuningResult, TuneError> {
        seismic::NativeSearch::terminal_best(self)
    }
    fn next(&self) -> Option<seismic::Work> {
        seismic::NativeSearch::next(self)
    }
    fn forming(&self) -> Option<seismic::Forming> {
        seismic::NativeSearch::forming(self)
    }
    fn formed(&mut self, formed: seismic::Formed) -> Result<Duration, TuneError> {
        seismic::NativeSearch::formed(self, formed)
    }
    fn perform(
        &mut self,
        points: &mut dyn seismic::PointSource<'static, E>,
        before: Option<Instant>,
    ) -> Result<seismic::Performed, TuneError> {
        seismic::NativeSearch::perform(self, points, before)
    }
    fn release(&mut self, points: &mut dyn seismic::PointSource<'static, E>) {
        seismic::NativeSearch::release(self, points)
    }
    fn narrow(&mut self) -> bool {
        seismic::NativeSearch::narrow(self)
    }
    fn bound(&self) -> Option<Vec<(u64, u64)>> {
        seismic::NativeSearch::bound_allocations(self)
    }
    fn programs(&self) -> u64 {
        seismic::NativeSearch::held_programs(self)
    }
    fn give_up_programs(&mut self) {
        seismic::NativeSearch::give_up_programs(self)
    }
    fn largest_footprint(&self) -> Option<u64> {
        seismic::NativeSearch::largest_footprint(self)
    }
    fn longest_operation(&self) -> Duration {
        seismic::NativeSearch::longest_operation(self)
    }
    fn inputs_built(&self) -> seismic::Quote {
        seismic::NativeSearch::inputs_built(self)
    }
    fn service_measurements(&self) -> Vec<seismic::PointMeasurement> {
        seismic::NativeSearch::service_measurements(self)
    }
    fn reweigh(&mut self, weights: &[f64]) -> Result<bool, TuneError> {
        seismic::NativeSearch::reweigh(self, weights)
    }
    fn discovered(&self) -> bool {
        seismic::NativeSearch::discovered(self)
    }
    fn standing(&self) -> Standing {
        seismic::NativeSearch::standing(self)
    }
}

/// Typed routed work of a tuning unit for physics-based service time
/// estimation before baseline measurements exist.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RoutedWork {
    /// Experts in the weight stack (`E`) read by the unit.
    pub experts: u64,
    /// Experts selected per token (`K`).
    pub selected: u64,
    /// Weight projections applied per routed token-expert pair (`P`):
    /// `3` for gated gate+up+down (`routed_experts`), `2` for gated
    /// gate+up (`routed_expand`, `routed_gate_up`, `routed_experts_up`),
    /// `1` for down, up-only, or router projections.
    pub projections: u64,
    /// Input hidden width (`H`).
    pub hidden: u64,
    /// Expert intermediate width (`F`), or output width for router ops.
    pub features: u64,
}

/// Typed work description of a tuning unit for physics-based service time
/// estimation before baseline measurements exist, derived from typed geometry
/// and bound [`Element`]s without parsing entry names or binding strings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum UnitWork {
    /// Routed MoE or router projection.
    Routed {
        work: RoutedWork,
        /// Weight `Element`s read per active expert/projection (empty for
        /// weightless scatter/combine).
        weights: Vec<Element>,
    },
    /// Attention KV-cache scan/decode/prefill kernel whose work scales with
    /// context length (`point.context`).
    AttentionCache {
        kv_heads: u64,
        group_size: u64,
        head_dim: u64,
        /// Physical bytes stored per `(history row, kv_head)` across all
        /// KV planes of the chosen codec (`CodecSpec::bytes_per_head`).
        kv_bytes_per_head_token: u64,
    },
    /// Multi-segment dense projection (`project_segments`) with per-segment
    /// `(output_width, weight_element)`.
    Segments {
        k: u64,
        g: u64,
        segments: Vec<(u64, Element)>,
    },
    /// Dense matrix projection(s) of shape `(rows, cols)` repeated `groups`
    /// times across `weights` projections.
    Dense {
        rows: u64,
        cols: u64,
        groups: u64,
        weights: Vec<Element>,
    },
    /// State-update kernel (recurrent / state-space) advancing per-sequence
    /// FP32 matrix state `(heads, state_rows, state_cols)` plus projection I/O.
    MatrixState {
        heads: u64,
        state_rows: u64,
        state_cols: u64,
        projection_width: u64,
    },
    /// Weightless elementwise / index kernel over `width` elements per row.
    Elementwise { width: u64 },
}

/// Entry-specific tuning knowledge. One implementation exists per native
/// entry that declares tuning parameters. A unit's search keeps its case
/// from its census to its conclusion.
pub(crate) trait EntryTuning: Clone + 'static {
    type Entry: seismic::Entry;
    /// One argument set: every tensor its arguments borrow, owned, including
    /// the [`CaseState`]s its `&mut` parameters bind. Kept from a unit's
    /// census for its search.
    type Case: 'static;

    /// The semantic bindings, for reports.
    fn bindings(&self) -> String;
    /// Launches of the entry in one step of a row class it serves: one per
    /// layer the case binds, one for a per-step entry.
    fn launches(&self) -> usize;
    /// The value of every dimension the model fixes.
    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String>;
    /// Typed routed work for physics-based service time estimation before
    /// baseline measurements exist, avoiding entry-name heuristics.
    fn routed_work(&self) -> Option<RoutedWork> {
        None
    }
    /// Typed work description for physics-based service time estimation before
    /// baseline measurements exist, derived from typed geometry and bound
    /// [`Element`]s without entry-name or role-name string matching.
    fn unit_work(&self, statics: &BTreeMap<String, u64>) -> UnitWork;
    fn points(&self, limits: TuningLimits) -> Vec<PointShape>;

    /// The rows of `launch` this entry's call takes, which its points' rows
    /// stand for and its kernel is bound by: the step's rows, or a readout's
    /// projected rows.
    fn launch_rows(&self, launch: &Launch) -> u64 {
        launch.rows
    }
    /// The dimension name of the rows this entry's launch conditions and grid
    /// axes index by: `"M"` for entries operating on every step row, `"O"` for
    /// entries operating on an `out_rows` subset.
    fn row_dimension(&self) -> &'static str {
        "M"
    }
    /// Additional row boundaries where this entry's execution regime changes
    /// independently of its kernel declaration (e.g. small-grouped vs
    /// merged-pass prefill for `routed_experts` / `routed_experts_up`).
    /// [`ranged::row_ranges`] retains a cut only when the case has measured
    /// points on both sides of it, so range boundaries and tuning points agree
    /// by construction.
    fn row_regime_cuts(&self) -> &'static [u64] {
        &[]
    }
    /// Project a logical graph launch onto this entry's performance
    /// representative: the rows of the point that times it, none where the
    /// unit's kernel does not serve it (another kernel for the same layers
    /// does). Numerical support remains `points`/served dimensions.
    fn invocation_rows(&self, launch: &Launch, representatives: &[u64]) -> Option<u64> {
        let rows = self.launch_rows(launch);
        (rows > 0)
            .then(|| {
                representatives
                    .iter()
                    .copied()
                    .filter(|at| *at >= rows)
                    .min()
            })
            .flatten()
    }
    /// The dimensions of the calls the unit serves at shapes the inputs of
    /// its points `shapes` do not take (`seismic::PointSource::served`):
    /// none, unless a launch's requirements grow with a dimension every
    /// point holds at one value. A candidate that cannot launch at one of
    /// them is excluded as it is formed, and a stored choice that cannot is
    /// tuned again.
    fn served_dimensions(&self, _shapes: &[PointShape]) -> Vec<BTreeMap<String, u64>> {
        Vec::new()
    }
    /// Workload-informed admissible configurations to measure at the start
    /// of a search of the unit serving `rows` of the case's rows
    /// ([`ranged::Ranged`]; [`ranged::EVERY_ROW`] for a case tuned whole).
    /// A hint in another structural form replaces that form's usual
    /// nearest-default start within the same budget slot.
    fn search_starts(
        &self,
        _rows: &Range<u64>,
        _device: &Device,
        _implementation: &seismic::OnDevice,
        _statics: &NativeSpecialization,
        _limits: TuningLimits,
    ) -> Vec<ParameterValues> {
        Vec::new()
    }
    /// Numerical witnesses may include adversarial cases; only genuine served
    /// invocations belong to the performance workload. Real-weight rotations
    /// retain every layer by default.
    fn workload(&self, _cases: usize) -> seismic::WorkloadRotation {
        seismic::WorkloadRotation::All
    }
    /// The argument sets of one point, cycling distinct layers. An
    /// allocation the device refuses is [`BuildError::Refused`], which
    /// prices the point at its demand rather than failing the unit.
    fn rotation(
        &self,
        inputs: &mut TuningInputs<'_, '_>,
        point: &PointShape,
    ) -> Result<Vec<Self::Case>, BuildError>;
    fn args<'a>(case: &'a mut Self::Case) -> <Self::Entry as seismic::Entry>::Args<'a>;
    /// The states `case` lends through `&mut` parameters, by parameter name;
    /// none for an entry without them. Seismic rejects a point that binds a
    /// `&mut` parameter whose state is not listed here.
    fn state(_case: &Self::Case) -> Vec<(&'static str, &CaseState)> {
        Vec::new()
    }
    /// The entry's generated `native_tune[_with]`: a development survey of
    /// the unit.
    #[cfg(feature = "tuning-survey")]
    fn tune(
        &self,
        charges: &seismic::Charges,
        statics: &NativeSpecialization,
        points: &mut dyn seismic::PointSource<'_, Self::Entry>,
        validation: seismic::NumericalRequirement,
        strategy: Strategy,
    ) -> Result<TuningResult, TuneError>;
    /// Open the search of the unit at `statics`: the entry's generated
    /// `native_search[_with]`.
    fn open(
        &self,
        charges: &seismic::Charges,
        statics: &NativeSpecialization,
        validation: seismic::NumericalRequirement,
    ) -> Result<Box<dyn EntrySearch<Self::Entry>>, TuneError>;
    /// The entry's generated `native_digest[_with]`.
    fn digest(&self, device: &Device, statics: &NativeSpecialization) -> Result<String, TuneError>;
    /// Check a stored choice against the same device-augmented declaration
    /// that native preparation uses.
    fn stored_valid(&self, device: &Device, specialization: &NativeSpecialization) -> bool {
        self.entry()
            .specialization_valid(device, specialization)
            .unwrap_or(false)
    }
    /// The entry bound to the case's elements (its generated
    /// `native_entry[_with]`).
    fn entry(&self) -> seismic::BoundEntry<Self::Entry>;
}

/// Progress of tuning at load, for readiness reporting.
#[derive(Clone, Debug, PartialEq)]
pub enum TuningEvent {
    /// Mandatory baseline kernel compilation progress during the census phase
    /// (canonical defaults and untuned entries) before optional search starts.
    Compiling { completed: usize, total: usize },
    /// Milliseconds of tuning time spent so far, of the tuning budget.
    /// Reported when the search walk begins and after each unit it
    /// searches; nothing is reported when every unit is stored.
    Progress { completed: usize, total: usize },
    /// The selected device work starts, including resumed and composed units.
    WorkStarted {
        entry: &'static str,
        stage: seismic::Stage,
    },
    /// A unit's first optional work starts. How many configurations it can reach
    /// is reported with its result ([`SearchProgress`]): counting the
    /// declared domain here would enumerate it.
    Started {
        entry: &'static str,
        bindings: String,
        points: usize,
    },
    /// A development survey of a unit (feature `tuning-survey`) came this
    /// far through its configurations: reported once they are counted,
    /// before any is formed, and as each batch is formed and measured.
    Surveyed {
        entry: &'static str,
        bindings: String,
        progress: seismic::SurveyProgress,
    },
    /// A unit's mandatory work is done: when the units' canonical compiles
    /// began on the tuning clock (what the count walk took), what forming
    /// its canonical artifact took (its own compile, which ran beside the
    /// other units', and handing it to serving), and what publishing its
    /// record took.
    Mandatory {
        entry: &'static str,
        bindings: String,
        began_seconds: f64,
        forming_seconds: f64,
        publishing_seconds: f64,
    },
    /// The mandatory phase formed the entries without tuning parameters
    /// that the load after the search prepares, beside the units'
    /// canonical programs: how many, and what forming them took in all.
    Untuned {
        programs: usize,
        forming_seconds: f64,
    },
    /// A piece of a unit's optional work ran to its end: its forecast and
    /// what it took.
    Stage(StageRecord),
    /// The optional work stopped and a unit whose record had changed since
    /// it was published published it: what the publication was priced at
    /// (none while its class was unobserved), when it began on the tuning
    /// clock and what it took.
    Published {
        entry: &'static str,
        bindings: String,
        forecast_seconds: Option<f64>,
        began_seconds: f64,
        actual_seconds: f64,
    },
    /// A unit's complete record: once per unit, when its work at this load
    /// is over.
    Finished(TunedEntry),
    /// The load's optional work is over: what became of its budget.
    Budget(BudgetReport),
    /// A load found no stored record for a unit and prepared it at its
    /// canonical default. Nothing is published for it.
    Unprepared {
        entry: &'static str,
        bindings: String,
        statics: BTreeMap<String, u64>,
    },
    /// A development tuning pin (`pinned`, installed only by the harness) fixed a unit's
    /// configuration: the unit was not tuned. `configuration` is what the
    /// unit runs.
    Pinned {
        entry: &'static str,
        bindings: String,
        statics: BTreeMap<String, u64>,
        choice: PinnedChoice,
        configuration: Configuration,
    },
}

/// Where a pinned unit's configuration came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PinnedChoice {
    /// The configuration recorded for the unit.
    Replayed,
    /// Every unit runs its declared default (`TuningPin::Defaults`).
    Defaults,
    /// The recording has no configuration for the unit (a shape first
    /// prepared in this run): its declared default runs, untuned.
    NotReplayed,
}

/// Fresh counters from the current search, excluding stored records.
#[derive(Clone, Debug, PartialEq)]
pub struct TuningCounts {
    pub measured: usize,
    pub programs: usize,
}

/// One completed piece of optional work and its current-run counters.
/// Times are seconds; `began_seconds` is since tuning began.
#[derive(Clone, Debug, PartialEq)]
pub struct StageRecord {
    pub entry: &'static str,
    pub bindings: String,
    /// The unit's statics: with its entry and bindings, which unit.
    pub statics: BTreeMap<String, u64>,
    /// The unit's share of step time when the piece was started.
    pub share: f64,
    pub stage: seismic::Stage,
    pub counts: Option<TuningCounts>,
    /// The piece's whole price when it was started: the sum of its
    /// operations' class prices, and how many of its operations belonged
    /// to a class this load had not observed. A piece with an unpriced
    /// operation has no forecast.
    pub priced_seconds: f64,
    pub unpriced: usize,
    pub forecast_seconds: Option<f64>,
    pub began_seconds: f64,
    pub actual_seconds: f64,
    /// The part of `actual_seconds` the unit's search performed; the rest
    /// is the tuner's own work around it.
    pub searching_seconds: f64,
    pub interrupted: bool,
    /// The piece's compile, when it ran ahead on a worker while the device
    /// did other work: its price when the piece was started, and what it
    /// took. The piece's price and time above are then of the rest of it,
    /// on the device.
    pub formed: Option<FormedAhead>,
    /// Where the piece's time went by operation class, and what publishing
    /// the unit's record after it took.
    pub spent: seismic::Spent,
    /// What each raise of the device's clock did within the piece, and
    /// each establishment of its gauge, in order.
    pub raises: Vec<seismic::measure::Raise>,
    pub publishing_seconds: f64,
    /// The unit's served choice changed.
    pub promoted: bool,
}

/// What the engine may still claim in each memory domain, as read at one
/// moment ([`TuningRoom::now`]): what the device's store ledgers leave free
/// less the speed guarantee, with everything held then, the search's own
/// holdings among it, already taken. It is the platform's own bound on any
/// engine claim and not the load's plan: a search holds its units' weights
/// and its working memory together, which on a small model is more than
/// the load will hold, and it has ended before the load begins.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoomNow {
    /// What may still be charged in device storage's store.
    pub device_bytes: u64,
    /// What may still be claimed of host RAM, including compilation.
    pub host_bytes: u64,
    /// Device storage lies in host RAM, so the device's charges and the
    /// host's growth share its room.
    pub host_shared: bool,
}

/// The room a search is held to, asked at every decision: the load's
/// ledgers' at the reading the load holds ([`crate::LoadRoom`]), every
/// holding since counted, so what the search and its neighbours in the
/// process hold takes its room from the search's next admission, and the
/// search's room is the room the load was planned against.
pub trait TuningRoom {
    fn now(&self, device: &Device) -> RoomNow;
    /// The rate the machine frees memory at, a generic figure of it
    /// (`platform::ReleaseRate`): what giving a unit's
    /// inputs up is priced by before a give-up is observed.
    fn release(&self) -> crate::platform::ReleaseRate;
}

/// What a search held, against the ceiling it is held to.
///
/// The search runs in a process of its own, before the served model's
/// weights are loaded: everything it holds is its own. It may hold what the
/// platform lets the engine claim ([`TuningRoom`], read as it runs). A tuner given no room
/// has no ceiling. Work is admitted on what Seismic's ledgers count:
/// its charges on the device ([`seismic::DeviceLedgerView::charged`]) and the
/// host bytes of reference observations. Tuning's whole footprint, which
/// also holds host buffers, compiles and records, is read as each piece
/// ends and reported against its ceiling. The whole footprint is the
/// process's and, where the device's allocations lie outside it
/// (`device_separate`), the device's charges beside it, so that ceiling,
/// peak and margin count the same bytes on every backend.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TuningMemory {
    /// The most tuning's charges on the device may reach, as last read:
    /// what it held then and the device's room then ([`RoomNow::device_bytes`]);
    /// none when the tuner was given no room.
    pub ceiling_bytes: Option<u64>,
    /// The most tuning held as its ledgers count it: the device's
    /// high-water mark within any piece, with the host bytes of that
    /// piece's reference observations, since tuning began.
    pub held_peak_bytes: u64,
    /// The ceiling less that peak: negative when the invariant was broken.
    pub margin_bytes: Option<i64>,
    /// The process's footprint when the search's tuner was made, before it
    /// counted its units (what every growth of the process is counted
    /// from), the most it was when a piece ended, and what it was when the
    /// last one ended; none where the system reports none.
    pub process_began_bytes: Option<u64>,
    pub process_peak_footprint_bytes: Option<u64>,
    pub process_ended_bytes: Option<u64>,
    /// The runtime reports that the device's allocations lie outside the
    /// process's footprint: tuning's whole footprint is then the process's
    /// and the device's charges together. Elsewhere the process's footprint
    /// already counts them.
    pub device_separate: bool,
    /// What tuning's whole footprint may grow by, where the device's memory
    /// is the host's and the two are one domain, as last read: what it had
    /// grown by then and host RAM's room then. None where the device's
    /// memory is apart.
    pub footprint_ceiling_bytes: Option<u64>,
    /// The most tuning's whole footprint grew since it began, as read when
    /// each piece ended: the growth of the process's footprint, with what
    /// tuning held on a separate device at most within that piece.
    pub footprint_peak_bytes: Option<u64>,
    /// That ceiling less that growth: negative when tuning's whole
    /// footprint passed it.
    pub footprint_margin_bytes: Option<i64>,
    /// Host RAM the platform lets the engine claim, including compiles and
    /// process growth, as last read: what the process had grown by then and
    /// host RAM's room then, where host RAM is a domain apart from the
    /// device's memory. Where they are one, none: `footprint_ceiling_bytes`
    /// holds all of it, and one room owns it.
    pub host_ceiling_bytes: Option<u64>,
    /// The most the process's footprint had grown since tuning began: the
    /// peak of the footprint ([`seismic::ProcessMemory::footprint_peak`])
    /// less the footprint tuning began at (`process_began_bytes`).
    pub host_peak_bytes: Option<u64>,
    /// That peak is the most of the readings tuning took of the footprint
    /// (around every piece, at the end of every worker thread's job, and
    /// where a compile holds its program and what it formed), not a mark
    /// the system keeps: what the footprint was between two readings is
    /// not in it ([`seismic::ProcessMemory::PEAK_IS_SAMPLED`]).
    pub host_peak_sampled: bool,
    /// What the process's footprint had grown by when the optional work
    /// began, the pages the mandatory phase freed returned: the canonical
    /// programs and what forming them left. The optional work has the
    /// host ceiling less this.
    pub host_mandatory_bytes: Option<u64>,
    /// Every piece and burst of compiles that added more to the host than
    /// it was priced at, in order: each raised its price to what it added.
    pub mispriced: Vec<Mispricing>,
    /// The first piece refused for its bytes for good (its unit left the
    /// optional work for them, or waited for them when the ending began),
    /// as the room stood then; none when nothing was.
    pub no_room: Option<NoRoom>,
    /// The host ceiling less that growth: negative when tuning's host
    /// working set passed the load's planned host peak.
    pub host_margin_bytes: Option<i64>,
    /// The most one piece of each unit's work added to the process's
    /// footprint, apart for pieces with the unit's inputs resident and
    /// pieces that build them: what the unit's next piece is taken to add
    /// to the host ([`allocation::Unit::host_footprint`]).
    pub host_added_by_unit: Vec<HostAdded>,
    /// The host bytes one thread of a compile holds while it runs: the
    /// most the host's room fell over compiles that ran at once
    /// ([`compile_wave_price`]), for each thread that compiled, wherever
    /// the compiles' memory lies. What a compile started ahead of its piece
    /// is admitted on ([`allocation::Unit::compile_host`]).
    pub compile_host_bytes: u64,
    /// Device charges when the mandatory phase began and when it ended.
    pub began_bytes: u64,
    pub mandatory_bytes: u64,
    /// The device's high-water mark over the optional work, within pieces
    /// included, and what was charged when the optional work ended.
    pub peak_bytes: u64,
    pub ended_bytes: u64,
    /// What the pieces of each class left held, in sum: discovery leaves a
    /// unit's built inputs and its defaults' observations, measurement its
    /// challengers' programs, kernels and observations.
    pub held_by_class: Vec<(seismic::Stage, i64)>,
    /// What each unit's pieces left held, in sum.
    pub held_by_unit: Vec<(String, i64)>,
    /// The process's peak resident set when the optional work ended, as
    /// the operating system counts it (`getrusage`): everything the
    /// process held, on the device or not, within pieces included.
    pub process_peak_bytes: Option<u64>,
    /// The process's memory by what holds it ([`seismic::ProcessMemory`]):
    /// when tuning began, when a piece ended at the most footprint, when
    /// the optional work ended, and once the pages tuning freed were
    /// returned to the system ([`seismic::return_freed_pages`]).
    pub breakdown_began: seismic::ProcessMemory,
    pub breakdown_peak: seismic::ProcessMemory,
    pub breakdown_ended: seismic::ProcessMemory,
    pub breakdown_returned: seismic::ProcessMemory,
    /// What returning freed pages took the footprint down by over the
    /// search, and what the returning took. The search's process exits
    /// when it ends and no load runs in it, so what the search leaves in
    /// its process is carried by nothing and is not reported.
    pub returned_bytes: u64,
    pub returning_seconds: f64,
}

/// The most one piece of a unit's work added to the process's footprint:
/// with the unit's inputs `resident`, beyond them, as Seismic prices a
/// piece's device bytes beyond the inputs it keeps
/// ([`seismic::NativeSearch::largest_footprint`]); otherwise building them
/// as well. A unit's first piece built its inputs and was priced so, and a
/// DeepSeek V4.1 routed_experts unit was held to that 4.9 GB for a 4.2 MB
/// second point while its inputs stayed resident.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostAdded {
    pub unit: String,
    pub resident: bool,
    pub bytes: u64,
}

/// Work that added more to the host than it was priced at.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mispricing {
    /// A unit, for one of its pieces; `"compile"` for one thread of a
    /// burst of compiles.
    pub kind: String,
    /// What it was admitted on, and what it added.
    pub priced_bytes: u64,
    pub added_bytes: u64,
}

/// A piece refused for its bytes for good: with nothing in flight and the
/// pages tuning freed returned, it did not fit what was free with
/// everything another unit could give up for it, or needed more than the
/// optional work may ever hold. It is neither the budget running out nor a
/// unit's domain exhausted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NoRoom {
    /// The domains the piece was refused in, each as it stood then.
    pub domains: Vec<Room>,
    /// What a load holds on the host that the host ceiling has no term for
    /// ([`crate::planning::HostPeak::UNPLANNED`]): each would raise the
    /// ceiling by what a load really holds of it, were it planned.
    pub unplanned_holders: &'static [&'static str],
}

/// One memory domain at a stop for bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Room {
    /// `"device"`: the device's charges under what the platform lets the
    /// engine claim on it; `"footprint"`: where the device's memory is the
    /// host's, everything the process holds under that same ceiling;
    /// `"host"`: where it is apart, the process's footprint under what the
    /// platform lets the engine claim of host RAM.
    pub domain: &'static str,
    pub ceiling_bytes: u64,
    /// What tuning held in the domain, as measured, at the refusal.
    pub held_bytes: u64,
    /// What the refused piece was taken to add to the domain.
    pub footprint_bytes: u64,
    /// What the domain lacked for that piece.
    pub lacking_bytes: u64,
}

/// The process's peak resident set so far.
fn process_peak_bytes() -> Option<u64> {
    #[cfg(unix)]
    {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
        // SAFETY: `getrusage` writes a whole `rusage` to the pointer it is
        // given when it returns zero.
        let usage = unsafe {
            (libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) == 0)
                .then(|| usage.assume_init())
        }?;
        let peak = u64::try_from(usage.ru_maxrss).ok()?;
        // Bytes on macOS, kibibytes elsewhere.
        Some(if cfg!(target_os = "macos") {
            peak
        } else {
            peak.saturating_mul(1024)
        })
    }
    #[cfg(not(unix))]
    None
}

/// Whether the device's allocations are held by its driver beside the
/// process's footprint rather than in it
/// ([`Device::allocations_in_process_footprint`]: CPU and Metal allocations
/// and a host-memory CUDA device's are in it, other CUDA and Vulkan driver
/// memory is not). It decides whether
/// tuning's whole footprint adds the device's charges to the process's,
/// whatever store the executor places on: what the footprint reading
/// already counts is a fact of the runtime, not of the placement.
fn device_separate(device: &Device) -> bool {
    !device.allocations_in_process_footprint()
}

/// What the ledger counts the device store holding, the driver's memory
/// brought up to date first.
fn allocated(device: &Device) -> u64 {
    device.reconcile_driver_memory();
    device.allocated()
}

/// The most [`allocated`] has been since the device's high water was last
/// restarted, the driver's memory brought up to date first.
fn high_water(device: &Device) -> u64 {
    device.reconcile_driver_memory();
    device.high_water()
}

impl TuningMemory {
    /// What tuning holds now, as admission counts it: Seismic's charges on
    /// the device since tuning began.
    fn held(&self, device: &Device) -> u64 {
        allocated(device).saturating_sub(self.began_bytes)
    }

    /// What tuning holds now in all: what the process's footprint has
    /// grown by since it began (heap, compiles and whatever a toolchain or
    /// framework keeps, which no ledger counts) and, where the device's
    /// allocations lie outside the process (`device_separate`), its charges
    /// on the device beside it. A CPU or Metal device's allocations are in
    /// the footprint. None where the system reports no footprint.
    fn held_whole(&self, device: &Device) -> Option<u64> {
        let grown = seismic::ProcessMemory::footprint_now()?
            .saturating_sub(self.breakdown_began.footprint_bytes?);
        Some(if self.device_separate {
            self.held(device) + grown
        } else {
            grown
        })
    }

    /// The bytes tuning may still take in the domain the device allocates
    /// in, as `room` reads it now; none without a room. Where that domain
    /// is the host's, what is free is the lesser of the device's room and
    /// host RAM's, which everything tuning holds, the host's growth
    /// included, has already taken. Where the device's memory is apart,
    /// this is the device's room alone and the host has its own
    /// ([`TuningMemory::host_free`]). Either is held to what the runtime
    /// lets device storage still take ([`Device::room`]: its placement's
    /// paths, grants and stores, and its limit, which the reading bounds
    /// anew), so a piece the runtime would refuse is not admitted.
    fn free(&self, device: &Device, room: Option<RoomNow>) -> Option<u64> {
        let room = room?;
        let free = match room.host_shared {
            true => room.device_bytes.min(room.host_bytes),
            false => room.device_bytes,
        };
        Some(free.min(device.room(seismic::Contract::DeviceOnly)))
    }

    /// Whether tuning's device charges and its host growth share host
    /// RAM's ceiling: device storage's placement includes host RAM
    /// (`RoomNow::host_shared`, spec §2.8), and [`Self::free`] holds the
    /// whole footprint to it (`footprint_ceiling_bytes`). There host work
    /// no piece prices takes of [`Self::free`] beside the pieces
    /// ([`allocation::Unit::shared_host`]); elsewhere host RAM is a domain
    /// apart ([`Self::host_free`]).
    ///
    /// A piece's own host bytes are never among that work: Seismic prices
    /// a piece by everything it adds to what is held, the process's
    /// footprint with the device's charges where they lie outside it
    /// ([`seismic::PieceMemory`]), so its footprint already counts them.
    /// Counting them again, at the unit's host price
    /// ([`Self::host_added`]), which keeps the inputs its first piece built
    /// and its unit has held resident since, refused a DeepSeek V4.1
    /// routed_experts discovery point of 4.2 MB under 3.8 GB free on Metal
    /// for its first point's 4.9 GB, and made every other unit give its
    /// inputs up for it.
    fn shares_host_ceiling(&self) -> bool {
        self.footprint_ceiling_bytes.is_some()
    }

    /// What the process's footprint has grown by since tuning began: its
    /// host working set, where the device's memory is apart. The footprint
    /// is the one quantity on every system (anonymous and shared resident
    /// memory on Linux, the physical footprint on macOS): resident pages
    /// of mapped files, a compiler's own among them, are in neither, here
    /// or in the load this is held to.
    fn host_grown(&self) -> Option<u64> {
        Some(seismic::ProcessMemory::footprint_now()?.saturating_sub(self.process_began_bytes?))
    }

    /// The host bytes tuning may still take of host RAM where it is a
    /// domain apart, as `room` reads it now: everything held then, heap
    /// freed and not yet returned among it, already taken. Exceeded where
    /// none is left above the reserve. Unbounded without a room, and where
    /// the device's memory is the host's: there [`Self::free`] holds
    /// everything tuning holds to the one room, which owns all of it, and
    /// no second host room prices the same bytes again.
    fn host_free(&self, room: Option<RoomNow>) -> allocation::HostRoom {
        match room {
            None | Some(RoomNow { host_shared: true, .. }) => allocation::HostRoom::Unbounded,
            Some(RoomNow { host_bytes: 0, .. }) => allocation::HostRoom::Exceeded,
            Some(room) => allocation::HostRoom::Free(room.host_bytes),
        }
    }

    /// The most a piece of `unit`'s work has added to the process's
    /// footprint with its inputs `resident`, or building them
    /// ([`HostAdded`]); none before such a piece has run.
    fn host_added(&self, unit: &str, resident: bool) -> Option<u64> {
        self.host_added_by_unit
            .iter()
            .find(|added| added.unit == unit && added.resident == resident)
            .map(|added| added.bytes)
    }

    /// Record what a piece of `unit`'s work added to the process's
    /// footprint with its inputs `resident`, or building them: the price
    /// is the most one has added, and a piece that added more than the
    /// price it was admitted on is kept as a mispricing.
    fn host_piece(&mut self, unit: &str, resident: bool, added: u64) {
        match self
            .host_added_by_unit
            .iter_mut()
            .find(|price| price.unit == unit && price.resident == resident)
        {
            Some(price) if added > price.bytes => {
                self.mispriced.push(Mispricing {
                    kind: unit.to_owned(),
                    priced_bytes: price.bytes,
                    added_bytes: added,
                });
                price.bytes = added;
            }
            Some(_) => {}
            None => self.host_added_by_unit.push(HostAdded {
                unit: unit.to_owned(),
                resident,
                bytes: added,
            }),
        }
    }

    /// The bytes free when the optional work holds nothing, as `room`
    /// reads it now: what is free, and what the optional work holds beyond
    /// what the mandatory phase left held, the canonical programs serving
    /// takes. None without a room.
    fn capacity(&self, device: &Device, room: Option<RoomNow>) -> Option<u64> {
        let optional = self.held(device).saturating_sub(self.mandatory_bytes.saturating_sub(self.began_bytes));
        room.map(|room| room.device_bytes.saturating_add(optional))
    }

    /// Read `room` into the ceilings the report states: in each domain,
    /// what tuning holds there now and what is left of it now. Where the
    /// device's memory is the host's, the two are one domain, whose ceiling
    /// is the whole footprint's, and host RAM has none of its own.
    fn read_room(&mut self, device: &Device, room: RoomNow) {
        self.ceiling_bytes = Some(self.held(device).saturating_add(room.device_bytes));
        self.host_ceiling_bytes =
            (!room.host_shared).then(|| self.host_grown().unwrap_or(0).saturating_add(room.host_bytes));
        self.footprint_ceiling_bytes =
            room.host_shared.then(|| self.held_whole(device).unwrap_or(0).saturating_add(room.host_bytes));
    }

    /// Record what was held at most: `within`, a piece's own high-water
    /// mark, and what is held now that it ended.
    fn observe(&mut self, device: &Device, within: u64, room: Option<RoomNow>) {
        if let Some(room) = room {
            self.read_room(device, room);
        }
        let footprint = seismic::ProcessMemory::footprint_now();
        if footprint > self.process_peak_footprint_bytes {
            self.breakdown_peak = seismic::ProcessMemory::read();
        }
        self.process_peak_footprint_bytes = self.process_peak_footprint_bytes.max(footprint);
        self.peak_bytes = self.peak_bytes.max(
            high_water(device),
        );
        self.held_peak_bytes = self
            .held_peak_bytes
            .max(within.saturating_sub(self.began_bytes))
            .max(self.held(device));
        self.margin_bytes = self
            .ceiling_bytes
            .map(|ceiling| ceiling as i64 - self.held_peak_bytes as i64);
        self.process_ended_bytes = footprint;
        let held_within = within
            .saturating_sub(self.began_bytes)
            .max(self.held(device));
        let grown = footprint.zip(self.process_began_bytes).map(|(now, began)| {
            now.saturating_sub(began) + if self.device_separate { held_within } else { 0 }
        });
        self.footprint_peak_bytes = self.footprint_peak_bytes.max(grown);
        self.footprint_margin_bytes = self
            .footprint_ceiling_bytes
            .zip(self.footprint_peak_bytes)
            .map(|(ceiling, peak)| ceiling as i64 - peak as i64);
        // The footprint's high-water mark: the system's own where it keeps
        // one, and what the process held between two readings is then in
        // it; elsewhere the most of the readings taken.
        self.host_peak_sampled = seismic::ProcessMemory::PEAK_IS_SAMPLED;
        self.host_peak_bytes = self.host_peak_bytes.max(
            seismic::ProcessMemory::footprint_peak()
                .zip(self.process_began_bytes)
                .map(|(peak, began)| peak.saturating_sub(began)),
        );
        self.host_margin_bytes = self
            .host_ceiling_bytes
            .zip(self.host_peak_bytes)
            .map(|(ceiling, peak)| ceiling as i64 - peak as i64);
    }

    /// The threads the host's room affords compiles that run at once, each
    /// at the price a thread's compile was observed to hold
    /// (`compile_host_bytes`): within host RAM's own room, and within the
    /// device's room where they share it ([`Self::shares_host_ceiling`]);
    /// none where neither bounds them. Before a compile has been observed
    /// no room can be divided by its price, and compiles run one at a time.
    /// Owed work is not refused, so it is afforded one thread at the
    /// least.
    fn compile_threads(&self, device: &Device, room: Option<RoomNow>) -> Option<usize> {
        let price = self.compile_host_bytes;
        // Compiles are host work of no device bytes: where host RAM's
        // ceiling is shared, their bytes take of the device's room
        // ([`allocation::shared_host`]).
        let shared = self
            .free(device, room)
            .filter(|_| allocation::shared_host(self.shares_host_ceiling(), price) > 0);
        let host = match (self.host_free(room), shared) {
            (allocation::HostRoom::Free(host), Some(shared)) => {
                allocation::HostRoom::Free(host.min(shared))
            }
            (allocation::HostRoom::Unbounded, Some(shared)) => allocation::HostRoom::Free(shared),
            (host, _) => host,
        };
        match host {
            allocation::HostRoom::Unbounded => None,
            _ if price == 0 => Some(1),
            allocation::HostRoom::Free(free) => Some((free / price) as usize),
            allocation::HostRoom::Exceeded => Some(0),
        }
    }

    /// A compile wave held `held` bytes on each of its threads: the price
    /// the next is admitted on rises to it, a rise past a price already
    /// set kept as a mispricing.
    fn price_compiles(&mut self, held: u64) {
        let priced = self.compile_host_bytes;
        if held > priced {
            if priced > 0 {
                self.mispriced.push(Mispricing {
                    kind: "compile".into(),
                    priced_bytes: priced,
                    added_bytes: held,
                });
            }
            self.compile_host_bytes = held;
        }
    }

    /// Return the pages tuning freed to the system, and count what that
    /// took the footprint down by.
    fn return_freed_pages(&mut self) {
        let began = Instant::now();
        self.returned_bytes += seismic::return_freed_pages();
        self.returning_seconds += began.elapsed().as_secs_f64();
    }

    fn piece(&mut self, unit: String, stage: seismic::Stage, before: u64, after: u64) {
        let held = after as i64 - before as i64;
        match self
            .held_by_class
            .iter_mut()
            .find(|(class, _)| *class == stage)
        {
            Some((_, sum)) => *sum += held,
            None => self.held_by_class.push((stage, held)),
        }
        match self.held_by_unit.iter_mut().find(|(name, _)| *name == unit) {
            Some((_, sum)) => *sum += held,
            None => self.held_by_unit.push((unit, held)),
        }
    }
}

/// A piece's compile that ran ahead of it: its price and what it took.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct FormedAhead {
    pub priced_seconds: f64,
    pub unpriced_operations: usize,
    pub actual_seconds: f64,
}

/// What became of one tuning run's budget, over its rounds that searched.
/// Times are seconds on the run's tuning clock.
#[derive(Clone, Debug, PartialEq)]
pub struct BudgetReport {
    /// When the run's budget ended: its last search's tuning budget from
    /// when that search began, excluding mandatory formation (`census`).
    pub budget_seconds: f64,
    /// Tuning time when the optional work ended, the records its units
    /// owed published.
    pub used_seconds: f64,
    /// What publishing those records took, part of `used_seconds`.
    pub settling_seconds: f64,
    /// Budget left then: no work remained whose price fit it.
    pub unused_seconds: f64,
    /// Time past the budget then: what work in flight when the budget
    /// ended ran beyond it, a piece performed or an abandoned compile.
    /// Recorded, never a failure.
    pub overrun_seconds: f64,
    /// Pieces of work started.
    pub stages: usize,
    /// The work still offered when the allocator stopped, none of which
    /// fit.
    pub refused: Vec<RefusedOffer>,
    /// The pieces in flight when the allocator's ending began, never
    /// measured ([`allocation::Abandoned`]).
    pub abandoned: Vec<AbandonedPiece>,
    /// Every unit that gave its inputs up, in order
    /// ([`allocation::Released`]).
    pub released: Vec<ReleasedInputs>,
    /// The allocator's own work between the last piece and its stop.
    pub ending: EndingReport,
    pub memory: TuningMemory,
}

impl BudgetReport {
    /// A run's report after a later round of it: the budget, the time and
    /// the allocator's ending of the later, on the run's clock, and the
    /// memory as the tuner last recorded it; the time past each round's
    /// budget, the publishing, the pieces and what each round refused,
    /// abandoned and released, of both.
    fn then(mut self, later: Self) -> Self {
        self.settling_seconds += later.settling_seconds;
        self.overrun_seconds += later.overrun_seconds;
        self.stages += later.stages;
        self.refused.extend(later.refused);
        self.abandoned.extend(later.abandoned);
        self.released.extend(later.released);
        Self {
            budget_seconds: later.budget_seconds,
            used_seconds: later.used_seconds,
            unused_seconds: later.unused_seconds,
            ending: later.ending,
            memory: later.memory,
            ..self
        }
    }
}

/// The allocator's own work from the end of the last piece performed to
/// its stop, beside the publications settled there
/// ([`allocation::Ending`]). Times are seconds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EndingReport {
    /// Tuning time when the last piece performed ended.
    pub began_seconds: f64,
    /// What the start of that piece held back for the allocator's own
    /// ending.
    pub held_seconds: f64,
    /// The allocator's passes since and what deciding in them took.
    pub passes: usize,
    pub deciding_seconds: f64,
    /// The pieces narrowed since and what narrowing them took.
    pub narrowed: usize,
    pub narrowing_seconds: f64,
    /// The units that gave their inputs up since and what that took.
    pub released: usize,
    pub releasing_seconds: f64,
    /// Waiting, once everything owed was settled, for the compiles of
    /// abandoned pieces to end.
    pub draining_seconds: f64,
}

/// A piece admitted whose measurement never ran: the allocator's ending
/// began first. Its price, when it was started and what its compile took.
#[derive(Clone, Debug, PartialEq)]
pub struct AbandonedPiece {
    pub unit: String,
    pub stage: seismic::Stage,
    pub priced_seconds: f64,
    pub unpriced_operations: usize,
    pub began_seconds: f64,
    pub formed_seconds: f64,
}

/// A piece of work still offered when the allocator stopped, its price in
/// seconds and in bytes, and which of the two it did not fit.
#[derive(Clone, Debug, PartialEq)]
pub struct RefusedOffer {
    pub unit: String,
    pub stage: seismic::Stage,
    pub priced_seconds: f64,
    pub unpriced_operations: usize,
    pub footprint_bytes: u64,
    pub unpriced_footprints: usize,
    /// `"seconds"`: what remained of the budget; `"bytes"`: what was free
    /// under the ceiling with every other unit's inputs given up.
    pub reason: &'static str,
    /// What each unpriced footprint was held to.
    pub largest_bytes: Option<u64>,
    /// When its bytes last found nothing to give up for them: what was
    /// free, and what giving up everything other units held would have
    /// returned ([`allocation::Starved`]).
    pub free_bytes: Option<u64>,
    pub given_up_bytes: Option<u64>,
}

/// A unit that gave its inputs up: when, what giving them up was taken to
/// return, and what was free under the ceiling before and after.
#[derive(Clone, Debug, PartialEq)]
pub struct ReleasedInputs {
    pub unit: String,
    pub began_seconds: f64,
    pub claimed_bytes: u64,
    pub free_before_bytes: Option<u64>,
    pub free_after_bytes: Option<u64>,
}

/// Where a tuning unit's choice came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TuningOrigin {
    /// Searched on the device at this load.
    Searched,
    /// A stored result of the same key: nothing was formed or measured.
    Stored,
}

/// The outcome of tuning one entry.
#[derive(Clone, Debug, PartialEq)]
pub struct TunedEntry {
    pub entry: &'static str,
    pub bindings: String,
    /// The original receipt, shared with observers without copying candidate
    /// measurements. Cached loads retain the same evidence as the first load:
    /// a stored unit's is the bytes taken with its choice, decoded by the
    /// observer that states it, not by the load.
    pub receipt: Receipt,
    pub overall: Configuration,
    /// Exact static domain of this unit, fixed by the same cache key.
    pub statics: BTreeMap<String, u64>,
    pub origin: TuningOrigin,
    /// Whether the chosen configuration was numerically qualified against its
    /// reference. `false` is the explicit canonical fallback: the declaration
    /// default, kept because the first-load allowance could not qualify a
    /// candidate or every candidate was rejected.
    pub qualified: bool,
    /// Whether the result's search reached its own end, read from the
    /// result itself, so a stored result reports what its first load did.
    pub stop: Option<SearchStop>,
    /// The coverage checks of the unit's leaders, from the result itself.
    pub coverage: Option<seismic::CoverageCheck>,
    /// How far a searched unit's search got at this load. Reported, not
    /// stored: nothing reads it to tune a unit again.
    pub progress: Option<SearchProgress>,
    /// Configurations the result records as measured (for a stored result,
    /// measured when it was searched).
    pub measured: usize,
    pub excluded: usize,
    /// Configurations rejected during formation or numerical qualification.
    /// A numerical rejection is a policy result, not necessarily a kernel defect.
    pub rejections: usize,
    /// The first qualification rejection's configuration and reason.
    pub first_rejection: Option<String>,
    /// Wall time of this unit at this load.
    pub seconds: f64,
    /// Where the search's time went; zero for a stored result.
    pub time: TuningTime,
}

/// How far one unit's search got within the tuning time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SearchProgress {
    /// The unit's share of expected step time at its defaults.
    pub share: f64,
    /// Pieces of optional work the unit was given.
    pub stages: usize,
    /// Where the unit stood when the load's optional work ended: its served
    /// cost, the configurations measured of those it can reach, and the
    /// programs formed.
    pub standing: Standing,
}

pub trait TuningObserver {
    fn event(&self, event: &TuningEvent);

    /// Whether this observer reads [`TunedEntry::receipt`] from
    /// [`TuningEvent::Finished`]. Defaults to `true` so observers that
    /// forward finished entries to a trace always receive receipts; observers
    /// that ignore receipts return `false` to skip reading stored evidence
    /// files from disk on matching cache hits.
    fn needs_receipts(&self) -> bool {
        true
    }
}

/// An observer for hosts that do not report tuning progress.
pub struct UnreportedTuning;

impl TuningObserver for UnreportedTuning {
    fn event(&self, _event: &TuningEvent) {}

    fn needs_receipts(&self) -> bool {
        false
    }
}

/// What tuning needs from the host: the model, its weights, and where
/// progress goes.
#[derive(Clone, Copy)]
pub struct TuningContext<'a> {
    pub definition: &'a ModelDefinition,
    pub weights: &'a dyn TuningWeightSource,
    pub observer: &'a dyn TuningObserver,
    /// Where final first-load choices are retained. `None` is an isolated
    /// preparation without durable reuse, not a continuation mechanism.
    pub cache: Option<&'a KernelCache>,
    /// The caller's numerical requirement: α.
    pub numerical_profile: &'a ResolvedNumericalProfile,
    pub settings: TuningSettings,
}

/// Inputs a case builds its argument sets from. Every tensor it returns is
/// owned by the caller's case.
/// Pseudo-random activation values in [-1, 1), per element type, generated
/// once and shared by every tuning input: a tensor is a window of the pool
/// its seed places.
#[derive(Default)]
pub(crate) struct Noise(std::cell::RefCell<HashMap<DType, Vec<u8>>>);

impl Noise {
    /// The bytes the pool holds.
    fn bytes(&self) -> u64 {
        self.0.borrow().values().map(|pool| pool.capacity() as u64).sum()
    }

    /// `count` encoded values of `dtype` at the window `seed` places.
    fn window(&self, dtype: DType, count: usize, seed: u64) -> Result<Vec<u8>, String> {
        let (size, encode): (usize, fn(f32, &mut Vec<u8>)) = match dtype {
            DType::F32 => (4, |value, bytes| {
                bytes.extend_from_slice(&value.to_le_bytes())
            }),
            DType::BF16 => (2, |value, bytes| {
                bytes.extend_from_slice(&((value.to_bits() >> 16) as u16).to_le_bytes())
            }),
            DType::F16 => (2, |value, bytes| {
                bytes.extend_from_slice(&seismic::f16_bits(value).to_le_bytes())
            }),
            other => {
                return Err(format!(
                    "tuning activations support f32, bf16 and f16, not {other:?}"
                ));
            }
        };
        let mut pools = self.0.borrow_mut();
        let pool = pools.entry(dtype).or_default();
        // Twice the largest request, so windows at different seeds differ.
        let wanted = count
            .checked_mul(2 * size)
            .ok_or("tuning activation overflows")?;
        if pool.len() < wanted {
            let mut state = (pool.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
            pool.reserve(wanted - pool.len());
            while pool.len() < wanted {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                encode(((state >> 40) as f32 / (1u64 << 23) as f32) - 1.0, pool);
            }
        }
        let windows = (pool.len() / size - count + 1) as u64;
        let start = (seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 16) % windows;
        let start = start as usize * size;
        Ok(pool[start..start + count * size].to_vec())
    }
}

/// What a case's static values derive from: the model, its load plan and the
/// engine's bounds. No device.
#[derive(Clone, Copy)]
pub(crate) struct ModelInputs<'a> {
    pub definition: &'a ModelDefinition,
    pub limits: TuningLimits,
    pub load: &'a ModelLoadPlan,
}

impl ModelInputs<'_> {
    /// The operator of the sublayer whose weights `scope` names: the first
    /// scope of a case's layers (every layer of one binding shares its
    /// statics).
    pub fn operator(&self, scopes: &[WeightScope]) -> Result<&Operator, String> {
        let scope = *scopes
            .first()
            .ok_or("a tuning case needs at least one layer")?;
        // A branch's operator is its own within its sublayer's branches.
        if let WeightScope::TargetBranch { sublayer, branch } = scope {
            let Operator::Parallel(branches) =
                self.operator(&[WeightScope::TargetSublayer(sublayer)])?
            else {
                return Err(format!("{scope:?} names no parallel sublayer"));
            };
            return branches
                .get(branch as usize)
                .map(|value| &value.op)
                .ok_or_else(|| format!("{scope:?} names no branch of the model"));
        }
        let (blocks, index) = match scope {
            WeightScope::TargetSublayer(index) => (
                self.definition
                    .decoder
                    .blocks
                    .get(index.block as usize)
                    .map(|block| &block.sublayers),
                index,
            ),
            WeightScope::HeadSublayer(index) => (
                self.definition
                    .head
                    .as_ref()
                    .and_then(|head| {
                        head.blocks
                            .iter()
                            .flat_map(|block| &block.blocks)
                            .nth(index.block as usize)
                    })
                    .map(|block| &block.sublayers),
                index,
            ),
            WeightScope::DraftSublayer(index) => (
                self.definition
                    .draft
                    .as_ref()
                    .and_then(|draft| draft.blocks.get(index.block as usize))
                    .map(|block| &block.sublayers),
                index,
            ),
            other => return Err(format!("{other:?} names no sublayer")),
        };
        blocks
            .and_then(|sublayers| sublayers.get(index.sublayer as usize))
            .map(|sublayer| &sublayer.op)
            .ok_or_else(|| format!("{scope:?} names no sublayer of the model"))
    }

    /// The sublayer and residual form named by the first tuning scope.
    fn sublayer(
        &self,
        scopes: &[WeightScope],
    ) -> Result<Option<(&Sublayer, &ResidualForm)>, String> {
        let scope = *scopes
            .first()
            .ok_or("a tuning case needs at least one layer")?;
        let (block, index, residual) = match scope {
            WeightScope::TargetSublayer(index) => (
                self.definition.decoder.blocks.get(index.block as usize),
                index,
                &self.definition.decoder.residual,
            ),
            WeightScope::HeadSublayer(index) => {
                let (head, block) = self
                    .definition
                    .head
                    .as_ref()
                    .and_then(|head| {
                        head.blocks
                            .iter()
                            .flat_map(|head| head.blocks.iter().map(move |block| (head, block)))
                            .nth(index.block as usize)
                    })
                    .ok_or("head tuning scope has no block")?;
                (Some(block), index, &head.residual)
            }
            WeightScope::DraftSublayer(index) => {
                let draft = self
                    .definition
                    .draft
                    .as_ref()
                    .ok_or("draft tuning scope without a draft definition")?;
                (draft.blocks.get(index.block as usize), index, &draft.residual)
            }
            _ => return Ok(None),
        };
        block
            .and_then(|block| block.sublayers.get(index.sublayer as usize))
            .map(|sublayer| Some((sublayer, residual)))
            .ok_or_else(|| format!("{scope:?} names no sublayer of the model"))
    }

    /// The residual join of the sublayers `scopes` name (`scatter`): its
    /// streams `SN` and join width `IN` (`StreamsGeometry::join_width`) for
    /// a scatter into the hyper-connection streams, else (1, 0).
    pub fn join(&self, scopes: &[WeightScope]) -> Result<(u64, u64), String> {
        match self.sublayer(scopes)? {
            Some((
                Sublayer {
                    output: OutputForm::Scatter,
                    ..
                },
                residual,
            )) => {
                let geometry = crate::operators::streams::StreamsGeometry::from_residual(self.definition.decoder.hidden, residual)
                    .map_err(|error| error.to_string())?
                    .ok_or("the sublayer has a single residual stream")?;
                Ok((geometry.streams, geometry.join_width()))
            }
            _ => Ok((1, 0)),
        }
    }

    /// The input form of the sublayers `scopes` name (`form_input`,
    /// `SublayerSource::form`): its parts `PT` and norm extent `NM`, a
    /// low-rank site's collapsed row without a norm, else one row normalized
    /// by a norm of `width` (a Sinkhorn site's input among them).
    pub fn input_form(&self, scopes: &[WeightScope], width: u64) -> Result<(u64, u64), String> {
        match self.sublayer(scopes)? {
            Some((
                Sublayer {
                    input: input @ InputNorm::HyperConnectionMix(_),
                    ..
                },
                _,
            )) => {
                let source = crate::operators::sublayer_source(input).map_err(|error| error.to_string())?;
                let [(_, parts), (_, norm)] = source.form().dimensions(width);
                Ok((parts, norm))
            }
            _ => Ok((1, width)),
        }
    }

    /// The input form of a readout normalized by the norm of `scope`: a
    /// low-rank exit site's collapsed row without a norm (`PT = 1, NM = 0`),
    /// or the final row normalized by a norm of `width` (`PT = 1, NM = width`).
    pub fn readout_form(&self, scope: WeightScope, width: u64) -> Result<(u64, u64), String> {
        let form = match scope {
            WeightScope::Target => InputForm::exit(&self.definition.decoder),
            WeightScope::HeadBlock(index) => {
                let block = self
                    .definition
                    .head
                    .as_ref()
                    .and_then(|head| head.blocks.get(index as usize))
                    .ok_or("head readout scope is absent")?;
                InputForm::read(matches!(
                    block.residual,
                    magnitude_family_contracts::ResidualForm::HyperConnections(_)
                ))
            }
            _ => InputForm::SINGLE,
        };
        let [(_, parts), (_, norm)] = form.dimensions(width);
        Ok((parts, norm))
    }

    /// The planned shape of one weight role.
    pub fn weight_shape(&self, scope: WeightScope, kind: WeightKind) -> Result<Vec<u64>, String> {
        Ok(weights::weight_plan(self.load, scope, kind)?.shape.clone())
    }

    /// The planned extent of one weight role's accumulator-scale port (0
    /// without a second-level scale).
    pub fn scale_extent(&self, scope: WeightScope, kind: WeightKind) -> Result<u64, String> {
        Ok(weights::weight_plan(self.load, scope, kind)?.scale_extent())
    }

    /// The planned inner row extent of one routed weight role's 2D scale port
    /// (`0` absent, `1` per-expert scalar, `N` per-row).
    pub fn scale_rows(&self, scope: WeightScope, kind: WeightKind) -> Result<u64, String> {
        Ok(weights::weight_plan(self.load, scope, kind)?.scale_rows())
    }

    /// Extent of `ExpertDown`'s scale when folded into router weights (`ES`),
    /// or `0` when per-row (applied in the down epilogue instead).
    pub fn down_route_scale_extent(&self, scope: WeightScope) -> Result<u64, String> {
        let plan = weights::weight_plan(self.load, scope, WeightKind::ExpertDown)?;
        Ok(match &plan.scale {
            Some(scale) if scale.folded_per_expert => scale.extent,
            _ => 0,
        })
    }

    /// `(DS, DR)` extents of `ExpertDown`'s epilogue 2D scale port (`(E, H)`
    /// when per-row, `(0, 0)` when absent or folded into router weights).
    pub fn down_epilogue_scale(&self, scope: WeightScope) -> Result<(u64, u64), String> {
        let plan = weights::weight_plan(self.load, scope, WeightKind::ExpertDown)?;
        Ok(match &plan.scale {
            Some(scale) if !scale.folded_per_expert => (scale.extent, scale.rows),
            _ => (0, 0),
        })
    }

    /// The planned packing bound of one weight role: its port's extent (0
    /// without a bound).
    pub fn packing(&self, scope: WeightScope, kind: WeightKind) -> Result<u64, String> {
        Ok(weights::weight_plan(self.load, scope, kind)?.bound)
    }
}

pub(crate) struct TuningInputs<'w, 'a> {
    model: ModelInputs<'a>,
    /// What the units' inputs are allocated through: the search's.
    pub charges: &'a seismic::Charges,
    pub weights: &'w mut TuningWeights<'a>,
    noise: &'w Noise,
    /// Tensors shared by the units of one tuning, by a name that identifies
    /// their contents.
    shared: &'w mut HashMap<String, Tensor>,
}

impl<'a> std::ops::Deref for TuningInputs<'_, 'a> {
    type Target = ModelInputs<'a>;

    fn deref(&self) -> &ModelInputs<'a> {
        &self.model
    }
}

impl TuningInputs<'_, '_> {
    /// Drop every weight and shared tensor no built input binds any more.
    fn release_unheld(&mut self) {
        self.weights.release_unheld();
        self.shared
            .retain(|_, tensor| weights::held_elsewhere(tensor));
    }
}

impl TuningInputs<'_, '_> {
    /// The layers of `point`'s argument sets, of a case's `scopes` (or of
    /// whatever else it holds one of per launch): up to [`ROTATION_LAYERS`]
    /// of them, spread over the model's depth, for decode rows (up to
    /// [`STREAMING_ROWS`]); the first alone for prefill rows.
    pub fn rotation_scopes<S: Clone>(scopes: &[S], point: &PointShape) -> Vec<S> {
        let layers = if point.rows <= STREAMING_ROWS {
            ROTATION_LAYERS
        } else {
            1
        };
        if scopes.len() <= layers {
            return scopes.to_vec();
        }
        (0..layers)
            .map(|index| scopes[index * scopes.len() / layers].clone())
            .collect()
    }

    /// The resident weight of one role, imported from the artifact into the
    /// resident representation and layout.
    pub fn weight(&mut self, scope: WeightScope, kind: WeightKind) -> Result<Tensor, BuildError> {
        self.weights.weight(scope, kind)
    }

    /// Concatenate one or more dense 2D resident weights of `scope` along rows
    /// in order (`kinds` non-empty, all sharing element and column width),
    /// matching runtime fused weight stacking (e.g. `SplitQkv` `G = 3`
    /// controllers).
    pub fn stack_weights(
        &mut self,
        scope: WeightScope,
        kinds: &[WeightKind],
    ) -> Result<Tensor, BuildError> {
        let mut iter = kinds.iter();
        let first_kind = *iter
            .next()
            .ok_or_else(|| BuildError::Failed("stack_weights requires at least one kind".into()))?;
        let first = self.weight(scope, first_kind)?;
        if kinds.len() == 1 {
            return Ok(first);
        }
        let element = first.element();
        let [first_rows, width] = match first.extents() {
            [rows, cols] => [*rows, *cols],
            other => {
                return Err(BuildError::Failed(format!(
                    "stack_weights expects 2D weight, got {other:?}"
                )));
            }
        };
        let mut total_rows = first_rows;
        let mut bytes = first.read_to_host()?;
        for &kind in iter {
            let next = self.weight(scope, kind)?;
            if next.element() != element {
                return Err(BuildError::Failed(format!(
                    "stack_weights element mismatch: {} vs {}",
                    element.name(),
                    next.element().name()
                )));
            }
            let [rows, cols] = match next.extents() {
                [rows, cols] => [*rows, *cols],
                other => {
                    return Err(BuildError::Failed(format!(
                        "stack_weights expects 2D weight, got {other:?}"
                    )));
                }
            };
            if cols != width {
                return Err(BuildError::Failed(format!(
                    "stack_weights width mismatch: {width} vs {cols}"
                )));
            }
            total_rows = total_rows
                .checked_add(rows)
                .ok_or_else(|| BuildError::Failed("stack_weights rows overflow".into()))?;
            bytes.extend_from_slice(&next.read_to_host()?);
        }
        Ok(Tensor::from_host(
            self.charges,
            element,
            &[total_rows, width],
            &bytes,
        )?)
    }

    /// The resident weight of one role as a decode launch of `scope` reads
    /// it ([`TuningWeights::decode_weight`]): a banked layer's stack of the
    /// bank's slots.
    pub fn decode_weight(&mut self, scope: WeightScope, kind: WeightKind) -> Result<Tensor, BuildError> {
        self.weights.decode_weight(scope, kind)
    }

    /// A weight's packing bound operand, as loading binds it: its bound, or
    /// an absent one (zero extent).
    pub fn bound(&mut self, scope: WeightScope, kind: WeightKind) -> Result<Tensor, BuildError> {
        match self.weights.bound(scope, kind)? {
            Some(bound) => Ok(bound),
            None => self.unit_scale(0),
        }
    }

    /// A consumer entry's norm port of `extent` (`NM`): the resident norm
    /// `kind`, or an empty `element` port when the input is a mix site's
    /// partials.
    pub fn input_norm(
        &mut self,
        scope: WeightScope,
        kind: WeightKind,
        element: Element,
        extent: u64,
    ) -> Result<Tensor, BuildError> {
        if extent == 0 {
            self.scratch(element, &[0])
        } else {
            self.weight(scope, kind)
        }
    }

    /// A unit accumulator-scale port of `extent` (absent at 0): the scale's
    /// value does not bear on a configuration's timing or agreement.
    pub fn unit_scale(&self, extent: u64) -> Result<Tensor, BuildError> {
        let count = usize::try_from(extent).map_err(|_| "scale extent exceeds usize")?;
        self.f32s(&[extent], &vec![1.0; count])
    }

    /// A unit 2D routed accumulator-scale port `[extent, rows]` (absent at `[0, 0]`).
    pub fn unit_scale_2d(&self, extent: u64, rows: u64) -> Result<Tensor, BuildError> {
        let total = extent
            .checked_mul(rows)
            .ok_or("2D scale extent overflows u64")?;
        let count = usize::try_from(total).map_err(|_| "2D scale extent exceeds usize")?;
        self.f32s(&[extent, rows], &vec![1.0; count])
    }

    /// A deterministic pseudo-random activation in [-1, 1).
    pub fn activation(
        &self,
        element: Element,
        extents: &[u64],
        seed: u64,
    ) -> Result<Tensor, BuildError> {
        let dtype = element
            .dtype()
            .ok_or_else(|| format!("tuning activations are not {}", element.name()))?;
        self.generated(element, extents, |count| {
            self.noise.window(dtype, count, seed)
        })
    }

    /// A tensor of `element` at `extents` whose bytes `generate` makes from
    /// its element count.
    pub fn generated(
        &self,
        element: Element,
        extents: &[u64],
        generate: impl FnOnce(usize) -> Result<Vec<u8>, String>,
    ) -> Result<Tensor, BuildError> {
        let count = element_count(extents)?;
        if element.dtype().is_none() {
            return Err(BuildError::Failed(format!(
                "generated tuning tensors are not {}",
                element.name()
            )));
        }
        let bytes = generate(count)?;
        Ok(Tensor::from_host(self.charges, element, extents, &bytes)?)
    }

    /// An `i32` tensor of `values`.
    pub fn i32s(&self, extents: &[u64], values: &[i32]) -> Result<Tensor, BuildError> {
        let bytes = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        Ok(Tensor::from_host(
            self.charges,
            Element::i32(),
            extents,
            &bytes,
        )?)
    }

    /// A `u32` tensor of `values`.
    pub fn u32s(&self, extents: &[u64], values: &[u32]) -> Result<Tensor, BuildError> {
        let bytes = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        Ok(Tensor::from_host(
            self.charges,
            Element::u32(),
            extents,
            &bytes,
        )?)
    }

    /// An `f32` tensor of `values`.
    pub fn f32s(&self, extents: &[u64], values: &[f32]) -> Result<Tensor, BuildError> {
        let bytes = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        Ok(Tensor::from_host(
            self.charges,
            Element::f32(),
            extents,
            &bytes,
        )?)
    }

    /// The `out_rows` gather selecting every one of `rows` rows in order.
    pub fn every_row(&self, rows: u64) -> Result<Tensor, BuildError> {
        let count = i32::try_from(rows).map_err(|_| "tuning rows exceed i32")?;
        self.i32s(&[rows], &(0..count).collect::<Vec<_>>())
    }

    /// A zeroed tensor owned by the case: outputs and tables the entry
    /// overwrites.
    pub fn scratch(&self, element: Element, extents: &[u64]) -> Result<Tensor, BuildError> {
        Ok(Tensor::zeros(self.charges, element, extents)?)
    }

    /// `tensor` lent to a `&mut` parameter that writes leading-axis rows
    /// `written`; their current contents are what every validated invocation
    /// starts from.
    pub fn state(&self, tensor: Tensor, written: Range<u64>) -> Result<CaseState, BuildError> {
        let region = tensor.slice_leading(written.start, written.end)?;
        let initial = region.read_to_host()?;
        Ok(CaseState {
            backing: tensor.clone(),
            tensor,
            written,
            region,
            initial: initial.into(),
            _slab: None,
        })
    }

    /// Back one tuning state plane with a single slab. The logical view is
    /// passed to the kernel; the physical span is retained for validation
    /// resets, which must write the slab rather than its address table.
    pub fn slab_state(
        &self,
        source: Tensor,
        view: u64,
        written: Range<u64>,
    ) -> Result<CaseState, BuildError> {
        if written.start >= written.end || written.end > view {
            return Err("slab tuning state has invalid row bounds".into());
        }
        let slab = self.slab(&source, view)?;
        let region = slab.region_rows(0, written.start, written.end - written.start)?;
        let tensor = slab.logical_region(0)?;
        Ok(CaseState {
            tensor,
            written,
            initial: region.read_to_host()?.into(),
            region,
            backing: slab.region_rows(0, 0, view)?,
            _slab: Some(Arc::new(slab)),
        })
    }

    /// A slab port's binding of `source` (`&slab`), which the entry only
    /// reads: one slab of its rows, or `source` itself when it has none,
    /// which a slab port takes as any tensor.
    pub fn slab_view(&self, source: Tensor) -> Result<SlabView, BuildError> {
        let rows = *source.extents().first().ok_or("slab tuning input has no row axis")?;
        if source.extents().contains(&0) {
            return Ok(SlabView { tensor: source, rows_per_slab: 1, _slab: None });
        }
        let slab = self.slab(&source, rows)?;
        Ok(SlabView {
            tensor: slab.logical_region(0)?,
            rows_per_slab: u32::try_from(rows).map_err(|_| "slab tuning input rows exceed u32")?,
            _slab: Some(Arc::new(slab)),
        })
    }

    /// One slab holding the first `rows` rows of `source`.
    fn slab(&self, source: &Tensor, rows: u64) -> Result<seismic::SlabTensor, BuildError> {
        let extents = source.extents();
        if rows == 0 || extents.first().is_none_or(|&held| rows > held) {
            return Err("a tuning slab has invalid row bounds".into());
        }
        let slab = crate::experts::pooled_slabs(
            self.charges,
            seismic::Contract::DeviceOnly,
            rows,
            rows,
            &[seismic::SlabRegion {
                element: source.element(),
                row_shape: extents[1..].to_vec(),
            }],
            1,
        )?;
        // Every row is written before the entry reads any.
        slab.add_slab(seismic::SlabFill::Unwritten)?;
        let bytes = source.slice_leading(0, rows)?.read_to_host()?;
        slab.region_rows(0, 0, rows)?.write_from_host(&bytes)?;
        Ok(slab)
    }

    /// The tensor `name` shared by the points of the entry being tuned,
    /// built on first use.
    pub fn shared(
        &mut self,
        name: String,
        build: impl FnOnce(&Self) -> Result<Tensor, BuildError>,
    ) -> Result<Tensor, BuildError> {
        if let Some(tensor) = self.shared.get(&name) {
            return Ok(tensor.clone());
        }
        let tensor = build(self)?;
        self.shared.insert(name, tensor.clone());
        Ok(tensor)
    }

    /// Row tables for `rows` rows over one request for each of `histories`,
    /// each with `context` accepted history rows in the ranges its entry
    /// names ([`history_placement`]), packed by the batch builder. Batch
    /// row `i` appends at history row `appends + i`, past every row any
    /// point reads, so no point's appends change another point's inputs.
    pub fn batch(
        &self,
        rows: u64,
        context: u64,
        histories: &[Vec<[i32; 2]>],
        appends: u64,
    ) -> Result<PackedRowTables, String> {
        let rows = usize::try_from(rows).map_err(|_| "tuning rows exceed usize")?;
        let slots = histories.len();
        let context = i32::try_from(context).map_err(|_| "tuning context exceeds i32")?;
        let appends = i32::try_from(appends).map_err(|_| "tuning history exceeds i32")?;
        if slots == 0 || slots > rows {
            return Err(format!("{slots} slots cannot share {rows} rows"));
        }
        let spans = histories.iter().map(Vec::len).max().unwrap_or(0);
        let vocabulary = usize::try_from(self.definition.decoder.active_vocabulary())
            .map_err(|_| "vocabulary exceeds usize")?;
        let token_mod = i32::try_from(vocabulary.min(1024)).unwrap_or(1024).max(1);
        let mut row_index = 0i32;
        let packed = histories
            .iter()
            .enumerate()
            .map(|(slot, visible)| {
                let count = rows / slots + usize::from(slot < rows % slots);
                Slot {
                    rows: (0..count)
                        .map(|offset| {
                            let position = context + offset as i32;
                            let destination = appends + row_index;
                            row_index += 1;
                            Row {
                                token: (offset as i32 * 7919 + slot as i32) % token_mod,
                                coordinates: [position, position, position, 0],
                                // One Token history domain.
                                histories: vec![RowHistory {
                                    visible: visible.clone(),
                                    fresh_start: 0,
                                    bidirectional_end: None,
                                    destination,
                                }],
                                demand: Demand::NONE,
                                select: None,
                            }
                        })
                        .collect(),
                    bank: slot as i32 + 1,
                    previous_tape: 0,
                    following_bank: (slots + slot) as i32 + 1,
                    stop: count as i32,
                    front: 0,
                }
            })
            .collect::<Vec<_>>();
        // The span class a store seals for the most spans a row sees.
        let limits = ClassLimits {
            rows,
            segments: spans.max(1).next_power_of_two(),
            slots: packed.len().max(1),
        };
        PackedRowTables::pack(&packed, vocabulary, limits).map_err(|error| error.to_string())
    }
}

fn element_count(extents: &[u64]) -> Result<usize, String> {
    crate::planning::elements(extents)
        .and_then(|count| usize::try_from(count).ok())
        .ok_or_else(|| "tuning tensor size overflows".to_owned())
}

/// An entry, its element bindings and the values it is fixed at
/// ([`FixedValues`]): what one tuning result applies to (a tuning unit).
pub(super) type TuningKey = (&'static str, String, FixedValues);

/// An entry, its element bindings and its static values: what a demand
/// walk collects a unit's launches by, whatever parameters the unit is
/// fixed at (it reads no choice).
pub(super) type DemandKey = (&'static str, String, BTreeMap<String, u64>);

/// The values a unit is fixed at, each kind apart: its statics, and each
/// parameter its call site fixes (a dependant's arithmetic,
/// [`Tuner::following`]). A declaration names a dimension static or a
/// parameter, never both.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) struct FixedValues {
    pub statics: BTreeMap<String, u64>,
    pub params: BTreeMap<String, u64>,
}

impl FixedValues {
    pub(super) fn of(fixed: &NativeSpecialization) -> Self {
        Self {
            statics: fixed.statics().clone(),
            params: fixed.params().clone(),
        }
    }

    /// The specialization they fix: each static a static, each parameter
    /// a parameter.
    pub(super) fn specialization(&self) -> NativeSpecialization {
        let statics = self
            .statics
            .iter()
            .fold(NativeSpecialization::new(), |spec, (name, value)| spec.with_static(name.clone(), *value));
        self.params
            .iter()
            .fold(statics, |spec, (name, value)| spec.with_param(name.clone(), *value))
    }

    /// Their text in a stored result's key: the statics, then the fixed
    /// parameters where the call site fixes any.
    fn key_text(&self) -> String {
        match self.params.is_empty() {
            true => format!("{:?}", self.statics),
            false => format!("{:?}\nfixed {:?}", self.statics, self.params),
        }
    }
}

/// The unit of `entry` at `bindings` and the values `fixed` holds.
pub(super) fn unit_key(
    entry: &'static str,
    bindings: String,
    fixed: &NativeSpecialization,
) -> TuningKey {
    (entry, bindings, FixedValues::of(fixed))
}

/// Each arithmetic parameter of `implementation` (`NativeParameter::
/// arithmetic`: one that changes the order of a result's arithmetic) at its
/// value in `choice`: what a dependant of the unit that chose `choice` is
/// fixed at ([`Tuner::following`]). Fails with the name of one `choice`
/// does not hold.
pub(super) fn arithmetic_of(
    implementation: &NativeImplementation,
    choice: &NativeSpecialization,
) -> Result<Vec<(String, u64)>, String> {
    implementation
        .params
        .iter()
        .filter(|parameter| parameter.arithmetic)
        .map(|parameter| {
            choice
                .param(&parameter.name)
                .map(|value| (parameter.name.clone(), value))
                .ok_or_else(|| parameter.name.clone())
        })
        .collect()
}

/// Where a preparation's tuning is. One [`Tuner`] walks the program once per
/// phase.
enum Phase<'a> {
    /// Recording each unit, its launches per step and whether it will
    /// search; nothing is formed or measured.
    Count {
        launches: HashMap<TuningKey, usize>,
        searching: Vec<TuningKey>,
        /// Each unit whose search the count opened, at the canonical
        /// default the mandatory phase publishes for it: its choice as it
        /// stands until its search promotes another.
        canonical: HashMap<TuningKey, NativeSpecialization>,
    },
    /// Every searching unit's mandatory work is done: it serves its
    /// published canonical default. The walk collects the units with
    /// optional work, in preparation order; nothing is formed or measured.
    Census {
        launches: HashMap<TuningKey, usize>,
        canonical: HashMap<TuningKey, NativeSpecialization>,
        units: Vec<Box<dyn SearchedUnit<'a> + 'a>>,
    },
    /// Every censused unit was searched ([`allocation`]) and its record is
    /// published: the end of a search. Nothing walks after it; a unit's
    /// published choice can still be read.
    Searched,
    /// A load's only phase: one walk reads each unit's stored record and
    /// prepares its choice. At a unit without a record the walk stops and
    /// reports it, or prepares the unit at its canonical default, as its
    /// host asked. Nothing is searched, measured or published.
    Serve(UnpreparedUnits),
}

/// One unit with optional work, whatever its entry: its opened search, its
/// case and the inputs built for it. It serves a published legal choice
/// throughout.
trait SearchedUnit<'a> {
    fn dependency_keys(&self) -> Vec<TuningKey> {
        Vec::new()
    }
    fn set_prerequisites(&mut self, _: Vec<usize>) {}
    fn prerequisites(&self) -> Vec<usize> {
        Vec::new()
    }
    fn key(&self) -> &TuningKey;
    /// The unit's time in each of the objective's `terms` at its defaults,
    /// as its census measured it ([`term_times`]).
    fn times(&self, terms: usize) -> Vec<f64>;
    /// Physics-based estimated service time in each of the objective's `terms`
    /// from already-known statics, element bindings, and point shapes, used to
    /// seed the workload objective before baseline discovery completes.
    fn estimated_times(&self, terms: usize) -> Vec<f64>;
    /// The unit's launch counts in each of the objective's `terms`.
    fn launches(&self, terms: usize) -> Vec<f64>;
    /// Weigh the unit's points again under `objective`, whose terms' times
    /// now stand on measurements.
    fn reweigh(&mut self, _objective: &Objective) -> Result<(), CatalogFailure> {
        Ok(())
    }
    /// Whether the unit's defaults are measured at every discovery point,
    /// so its times ([`SearchedUnit::times`]) are whole.
    fn discovered(&self) -> bool;
    fn share(&self) -> f64;
    fn set_share(&mut self, share: f64);
    /// The unit's next piece of optional work, priced in full.
    fn next(&self) -> Option<seismic::Work>;
    /// The compile of that piece, to run on a worker ahead of it.
    fn forming(&self) -> Option<seismic::Forming>;
    /// Hold what that compile formed, which took `took`.
    fn formed(
        &mut self,
        formed: seismic::Formed,
        took: Duration,
        tuner: &mut Tuner<'a>,
    ) -> Result<(), CatalogFailure>;
    /// Run that piece to its end; when it changed the unit's served choice,
    /// publish the unit's record with it. Returns the longest single
    /// operation the unit has completed.
    fn perform(
        &mut self,
        tuner: &mut Tuner<'a>,
        before: Duration,
    ) -> Result<Duration, CatalogFailure>;
    /// The process's footprint once the last piece's inputs were built or
    /// restored; none before a piece, or where the system reports none.
    fn resident_footprint(&self) -> Option<u64> {
        None
    }
    /// What the unit owes when the optional work stops, priced
    /// ([`allocation::Unit::owed`]).
    fn owed(&self, _worked: bool) -> seismic::Quote {
        seismic::Quote::default()
    }
    /// Publish the unit's record if its work changed it since it was
    /// published: the optional work has stopped.
    fn settle(&mut self, _: &mut Tuner<'a>) -> Result<(), CatalogFailure> {
        Ok(())
    }
    /// The allocations the unit's resident inputs bind, each its identity
    /// and bytes; none when it holds no inputs.
    fn bound(&self) -> Option<Vec<(u64, u64)>> {
        None
    }
    /// What building the inputs the unit holds took
    /// ([`allocation::Unit::built`]).
    fn built(&self) -> seismic::Quote {
        seismic::Quote::default()
    }
    /// Give up the inputs the unit holds.
    fn release(&mut self, _: &mut Tuner<'a>) {}
    /// The bytes of the formed programs the unit holds; zero when it holds
    /// none.
    fn programs(&self) -> u64 {
        0
    }
    /// Give up the formed programs the unit holds.
    fn give_up(&mut self) {}
    /// Offer the next piece with one challenger fewer; false when it has
    /// no fewer to offer (a piece that is one whole thing never has).
    fn narrow(&mut self) -> bool {
        false
    }
    /// The unit's next piece was refused for its bytes for good
    /// ([`allocation::Unit::refused_for_bytes`]).
    fn refused_for_bytes(&mut self, _: &mut Tuner<'a>) {}
    /// The most a single piece of the unit's operations has added to the
    /// bytes held beyond the inputs it kept resident; none until a piece
    /// of it has been measured.
    fn largest_footprint(&self) -> Option<u64> {
        None
    }
    /// The load's optional work is over: report the unit's record.
    fn finish(&mut self, tuner: &mut Tuner<'a>) -> Result<(), CatalogFailure>;
}

impl<'a> allocation::Unit for Box<dyn SearchedUnit<'a> + 'a> {
    fn discovered(&self) -> bool {
        (**self).discovered()
    }

    /// Recompute the shared served-work objective over active units. Discovered
    /// units contribute their measured baseline times; undiscovered units
    /// contribute their physics-based estimates calibrated to the measured
    /// units' timescale so discovered and undiscovered units compete on a
    /// single continuous scale from t=0.
    fn refresh(
        units: &mut [Self],
        members: &[bool],
        tuner: &mut Tuner<'a>,
    ) -> Result<(), CatalogFailure> {
        let objective = &mut tuner.invocations.objective;
        let terms = objective.terms.len();
        if terms == 0 {
            return Ok(());
        }
        // Calibrate estimated times to this device's measured timescale using
        // the geometric mean of (measured / estimated) across discovered units.
        let mut log_ratio_sum = 0.0_f64;
        let mut calibrated_count = 0usize;
        for (unit, &member) in units.iter().zip(members) {
            if !member || !unit.discovered() {
                continue;
            }
            let measured: f64 = unit.times(terms).into_iter().sum();
            let estimated: f64 = unit.estimated_times(terms).into_iter().sum();
            if measured > 0.0 && estimated > 0.0 {
                log_ratio_sum += (measured / estimated).ln();
                calibrated_count += 1;
            }
        }
        let scale = if calibrated_count > 0 {
            (log_ratio_sum / calibrated_count as f64).exp()
        } else {
            1.0
        };
        let times = units
            .iter()
            .zip(members)
            .filter(|(_, member)| **member)
            .map(|(unit, _)| {
                if unit.discovered() {
                    unit.times(terms)
                } else {
                    unit.estimated_times(terms)
                        .into_iter()
                        .map(|t| t * scale)
                        .collect()
                }
            })
            .collect::<Vec<_>>();
        // Scale each term's weight by its active launch coverage so a term
        // missing a unit that departed for bytes never inflates its survivors.
        let mut active_launches = vec![0.0_f64; terms];
        let mut total_launches = vec![0.0_f64; terms];
        for (unit, &member) in units.iter().zip(members) {
            let counts = unit.launches(terms);
            for term in 0..terms {
                total_launches[term] += counts[term];
                if member {
                    active_launches[term] += counts[term];
                }
            }
        }
        let weights = objective
            .terms
            .iter()
            .enumerate()
            .map(|(idx, term)| {
                let coverage = if total_launches[idx] > 0.0 {
                    active_launches[idx] / total_launches[idx]
                } else {
                    1.0
                };
                term.weight * coverage
            })
            .collect::<Vec<_>>();
        objective.measured = (0..terms)
            .map(|term| times.iter().map(|unit| unit[term]).sum())
            .collect();
        let units = units
            .iter_mut()
            .zip(members)
            .filter(|(_, member)| **member)
            .map(|(unit, _)| unit);
        for (unit, share) in units.zip(shares(&times, &weights)) {
            unit.set_share(share);
            unit.reweigh(objective)?;
        }
        Ok(())
    }
    fn prerequisites(&self) -> Vec<usize> {
        (**self).prerequisites()
    }
    type Context = Tuner<'a>;
    type Failure = CatalogFailure;
    type Forming = seismic::Forming;
    type Formed = seismic::Formed;

    fn share(&self) -> f64 {
        (**self).share()
    }

    fn next(&self) -> Option<seismic::Work> {
        (**self).next()
    }

    /// Units of one entry check the same untimed points.
    fn kind(&self) -> &'static str {
        self.key().0
    }

    fn forming(&self) -> Option<seismic::Forming> {
        (**self).forming()
    }

    fn formed(
        &mut self,
        formed: seismic::Formed,
        took: Duration,
        tuner: &mut Tuner<'a>,
    ) -> Result<(), CatalogFailure> {
        (**self).formed(formed, took, tuner)
    }

    fn perform(
        &mut self,
        tuner: &mut Tuner<'a>,
        before: Duration,
    ) -> Result<Duration, CatalogFailure> {
        let stage = (**self)
            .next()
            .expect("a unit performs the work it named")
            .stage;
        let device = &tuner.charges.device();
        let charged_before = allocated(device);
        let resident = <Self as allocation::Unit>::holding(self) > 0;
        let host_before = seismic::ProcessMemory::footprint_now();
        let peak_before = seismic::ProcessMemory::footprint_peak();
        device.restart_high_water();
        tuner.context.observer.event(&TuningEvent::WorkStarted {
            entry: (**self).key().0,
            stage,
        });
        let longest = (**self).perform(tuner, before)?;
        let unit = unit_name((**self).key());
        // What the piece added at its most: where the footprint's peak
        // rose while it ran, the peak over where it began (with what the
        // compiles in flight took meanwhile, which only prices it higher);
        // otherwise what it left added when it ended. A piece that began
        // with its unit's inputs resident prices the pieces that will; one
        // that built them prices building them again, and what it added
        // beyond them once built prices the pieces that keep them.
        if let Some((before, after)) = host_before.zip(seismic::ProcessMemory::footprint_now()) {
            let most = peak_before
                .zip(seismic::ProcessMemory::footprint_peak())
                .filter(|(before, peak)| peak > before)
                .map_or(after, |(_, peak)| peak.max(after));
            if resident {
                tuner.memory.host_piece(&unit, true, most.saturating_sub(before));
            } else {
                tuner.memory.host_piece(&unit, false, most.saturating_sub(before));
                let built = (**self).resident_footprint().map_or(before, |built| built.max(before));
                tuner.memory.host_piece(&unit, true, most.saturating_sub(built));
            }
        }
        tuner
            .memory
            .piece(unit, stage, charged_before, allocated(device));
        let within = high_water(device);
        let room = tuner.room_now();
        tuner.memory.observe(device, within, room);
        tuner.report_progress();
        Ok(longest)
    }

    /// Every allocation the unit's inputs bind; inputs held that bind no
    /// bytes are still held.
    fn holding(&self) -> u64 {
        (**self).bound().map_or(0, |bound| {
            bound
                .iter()
                .map(|(_, bytes)| bytes)
                .sum::<u64>()
                .max(1)
        })
    }

    /// The allocations the givers' inputs bind that no other unit's inputs
    /// bind, by the units' own bindings: the weights and shared planes the
    /// tuner keeps leave once no built input binds them (`release_unheld`),
    /// so an allocation returns when its last binder gives it up.
    fn returned(units: &[Self], givers: &[usize]) -> u64 {
        // Each allocation's bytes, and whether a unit not giving up binds it.
        let mut allocations = HashMap::<u64, (u64, bool)>::new();
        for (index, unit) in units.iter().enumerate() {
            let giving = givers.contains(&index);
            for (identity, bytes) in unit.bound().into_iter().flatten() {
                allocations.entry(identity).or_insert((bytes, false)).1 |= !giving;
            }
        }
        allocations
            .values()
            .filter(|(_, kept)| !kept)
            .map(|(bytes, _)| bytes)
            .sum()
    }

    fn built(&self) -> seismic::Quote {
        (**self).built()
    }

    fn release(&mut self, tuner: &mut Tuner<'a>) {
        // What the unit gives up is freed; its pages are returned when a
        // piece needs the room ([`allocation::Unit::reclaim`]) and when
        // tuning ends. Returning them at every release took 2.6 s of one
        // load's 47 s of tuning.
        (**self).release(tuner);
    }

    fn reclaim(tuner: &mut Tuner<'a>) {
        tuner.memory.return_freed_pages();
    }

    /// The pool of activation noise, twice the largest activation built.
    /// It lives in host RAM, relieving the shared device ceiling on unified
    /// memory or the separate host domain on discrete GPUs. It is generated
    /// again when a point is next built; its values are pseudo-random either
    /// way, and a point built again is observed again.
    fn spare(tuner: &Tuner<'a>) -> u64 {
        tuner.noise.bytes()
    }

    fn drop_spare(tuner: &mut Tuner<'a>) {
        tuner.noise = Noise::default();
        tuner.memory.return_freed_pages();
    }

    fn host_holding(&self, tuner: &Tuner<'a>) -> u64 {
        if <Self as allocation::Unit>::holding(self) == 0 {
            return 0;
        }
        tuner
            .memory
            .host_added(&unit_name((**self).key()), false)
            .unwrap_or(0)
    }

    fn programs(&self) -> u64 {
        (**self).programs()
    }

    fn give_up(&mut self, _: &mut Tuner<'a>) {
        (**self).give_up();
    }

    fn narrow(&mut self, _: &mut Tuner<'a>) -> bool {
        (**self).narrow()
    }

    /// The first refusal for bytes is stated as the room stood when it
    /// was made.
    fn refused_for_bytes(&mut self, tuner: &mut Tuner<'a>) {
        if tuner.memory.no_room.is_none() {
            if let Some(room) = tuner.room_now() {
                tuner.memory.read_room(&tuner.charges.device(), room);
            }
            tuner.memory.no_room = Some(tuner.no_room(self));
        }
        (**self).refused_for_bytes(tuner);
    }

    fn largest_footprint(&self) -> Option<u64> {
        (**self).largest_footprint()
    }

    fn owed(&self, worked: bool) -> seismic::Quote {
        (**self).owed(worked)
    }

    fn settle(&mut self, tuner: &mut Tuner<'a>) -> Result<(), CatalogFailure> {
        (**self).settle(tuner)
    }

    fn free(tuner: &Tuner<'a>) -> Option<u64> {
        tuner.memory.free(&tuner.charges.device(), tuner.room_now())
    }

    fn host_free(tuner: &Tuner<'a>) -> allocation::HostRoom {
        tuner.memory.host_free(tuner.room_now())
    }

    fn shares_host(tuner: &Tuner<'a>) -> bool {
        tuner.memory.shares_host_ceiling()
    }

    fn release_rate(tuner: &Tuner<'a>) -> Option<f64> {
        tuner.room.map(|room| room.release().bytes_per_second())
    }

    fn host_footprint(&self, tuner: &Tuner<'a>) -> Option<u64> {
        tuner.memory.host_added(
            &unit_name((**self).key()),
            <Self as allocation::Unit>::holding(self) > 0,
        )
    }

    fn compile_host(tuner: &Tuner<'a>) -> u64 {
        tuner.memory.compile_host_bytes
    }

    fn capacity(tuner: &Tuner<'a>) -> Option<u64> {
        tuner.memory.capacity(&tuner.charges.device(), tuner.room_now())
    }
}

/// A unit as the memory report names it.
fn unit_name(key: &TuningKey) -> String {
    format!("{} [{}]", key.0, key.1)
}

/// The tuning time since `0` began.
struct Elapsed(Instant);

impl allocation::Clock for Elapsed {
    fn now(&self) -> Duration {
        self.0.elapsed()
    }
}

/// A searching unit of case type `T`.
struct CaseUnit<'a, T: EntryTuning> {
    case: T,
    key: TuningKey,
    /// Its implementation as the device offers it ([`Tuner::offered_for`]).
    implementation: Rc<seismic::OnDevice>,
    statics: NativeSpecialization,
    /// Declared canonical default and validation reference at `statics`, held
    /// so every publication enforces the same terminal-choice contract as
    /// [`Tuner::stored`].
    defaults: NativeSpecialization,
    reference: NativeSpecialization,
    /// Full unfiltered logical statics derived directly from the model
    /// (`EntryTuning::statics`), independent of which axes a backend's
    /// specialization declares.
    logical_statics: BTreeMap<String, u64>,
    /// The unit's points, ascending in cost.
    shapes: Vec<PointShape>,
    /// The inputs built so far, kept for the unit's later work.
    cases: UnitCases<T::Case>,
    search: Box<dyn EntrySearch<T::Entry>>,
    share: f64,
    /// The wall time of the unit's work so far, its mandatory work
    /// included.
    spent: Duration,
    /// Pieces of optional work performed.
    stages: usize,
    /// The process's footprint once the last piece's inputs were resident
    /// ([`seismic::PieceMemory::resident_footprint`]).
    resident_footprint: Option<u64>,
    /// The next piece's compile, which ran ahead of it, and its price when
    /// it was started.
    formed: Option<FormedAhead>,
    forming_quote: Cell<Option<seismic::Quote>>,
    /// What publishing a unit's record has taken in this load: its class,
    /// the price of a conversion's publication and of the one the unit
    /// owes when the optional work stops.
    publishing: Rc<Cell<seismic::Observed>>,
    /// The unit's settled record is still owed: everything it published
    /// before the optional work stopped is provisional.
    unpublished: bool,
    /// The record as it was published when the optional work stopped.
    settled: Option<TuningResult>,
    marker: std::marker::PhantomData<&'a ()>,
}

/// The failure of tuning the unit `key` with `error`.
fn unit_failure(key: &TuningKey, error: impl ToString) -> CatalogFailure {
    CatalogFailure::Tuning {
        entry: key.0,
        bindings: key.1.clone(),
        outcome: error.to_string(),
    }
}

impl<'a, T: EntryTuning> SearchedUnit<'a> for CaseUnit<'a, T> {
    fn resident_footprint(&self) -> Option<u64> {
        self.resident_footprint
    }

    fn key(&self) -> &TuningKey {
        &self.key
    }

    fn times(&self, terms: usize) -> Vec<f64> {
        let measured = self.search.service_measurements();
        term_times(&self.shapes, terms, |shape| {
            measured
                .iter()
                .find(|point| point.point == shape.label)
                .map(|point| point.median_seconds)
        })
    }

    fn estimated_times(&self, terms: usize) -> Vec<f64> {
        let work = self.case.unit_work(&self.logical_statics);
        term_times(&self.shapes, terms, |shape| {
            Some(estimated_point_seconds(&work, shape))
        })
    }

    fn launches(&self, terms: usize) -> Vec<f64> {
        term_times(&self.shapes, terms, |_| Some(1.))
    }

    /// Re-apply the served objective weights whenever discovery or active
    /// peer refreshes update the objective.
    fn reweigh(&mut self, objective: &Objective) -> Result<(), CatalogFailure> {
        if !self.search.discovered() {
            return Ok(());
        }
        for point in &mut self.shapes {
            point.weight = point
                .terms
                .iter()
                .map(|(term, launches)| objective.weight(*term, *launches))
                .sum();
        }
        let weights = point_specs(&self.shapes)
            .into_iter()
            .map(|spec| spec.weight)
            .collect::<Vec<_>>();
        self.search
            .reweigh(&weights)
            .map(|_| ())
            .map_err(|error| unit_failure(&self.key, error))
    }

    fn discovered(&self) -> bool {
        self.search.discovered()
    }

    fn share(&self) -> f64 {
        self.share
    }

    fn set_share(&mut self, share: f64) {
        self.share = share;
    }

    /// The runtime prices the piece. A conversion that promotes publishes
    /// the unit's record with the choice: the adapter's one more operation,
    /// of a class this load observed when it published the unit's
    /// canonical default. The choice's program is the artifact the search
    /// compiled and stored, which any later load reads: nothing more is
    /// formed for it.
    fn next(&self) -> Option<seismic::Work> {
        let mut work = self.search.next()?;
        if matches!(
            work.stage,
            seismic::Stage::Promote | seismic::Stage::Confirm
        ) {
            work.quote.add(self.publishing.get().price(), 1);
        }
        Some(work)
    }

    /// A unit owes its settled record when the optional work stops, until
    /// it has published it.
    fn owed(&self, worked: bool) -> seismic::Quote {
        let mut owed = seismic::Quote::default();
        if self.unpublished || worked {
            owed.add(self.publishing.get().price(), 1);
        }
        owed
    }

    /// The optional work has stopped: the unit's record is published as it
    /// stands.
    fn settle(&mut self, tuner: &mut Tuner<'a>) -> Result<(), CatalogFailure> {
        if !self.unpublished {
            return Ok(());
        }
        self.reweigh(&tuner.invocations.objective)?;
        let began = Instant::now();
        let began_seconds = tuner.started.elapsed().as_secs_f64();
        let owed = self.owed(false);
        let result = tuner
            .publish(
                &self.key,
                true,
                |_device, choice| {
                    validate_choice_with_offered::<T>(
                        &self.implementation,
                        choice,
                        &self.shapes,
                        &self.defaults,
                        &self.reference,
                    )
                },
                || self.search.terminal_best(),
            )
            .map_err(|error| unit_failure(&self.key, error))?;
        self.unpublished = false;
        self.settled = Some(result);
        self.spent += began.elapsed();
        tuner.context.observer.event(&TuningEvent::Published {
            entry: self.key.0,
            bindings: self.key.1.clone(),
            forecast_seconds: owed.forecast().map(|forecast| forecast.as_secs_f64()),
            began_seconds,
            actual_seconds: began.elapsed().as_secs_f64(),
        });
        Ok(())
    }

    fn forming(&self) -> Option<seismic::Forming> {
        let forming = self.search.forming()?;
        self.forming_quote
            .set(self.search.next().map(|work| work.forming));
        Some(forming)
    }

    fn formed(
        &mut self,
        formed: seismic::Formed,
        took: Duration,
        _: &mut Tuner<'a>,
    ) -> Result<(), CatalogFailure> {
        // The compile's price as the piece was started with it: priced now,
        // it would read the programs it formed as live.
        let quote = self
            .forming_quote
            .take()
            .expect("a compile ran ahead of the unit's next piece");
        self.search
            .formed(formed)
            .map_err(|error| unit_failure(&self.key, error))?;
        self.spent += took;
        self.formed = Some(FormedAhead {
            priced_seconds: quote.priced.as_secs_f64(),
            unpriced_operations: quote.unpriced,
            actual_seconds: took.as_secs_f64(),
        });
        Ok(())
    }

    fn perform(
        &mut self,
        tuner: &mut Tuner<'a>,
        before: Duration,
    ) -> Result<Duration, CatalogFailure> {
        let work = self.next().expect("a unit performs the work it named");
        let began = Instant::now();
        let began_seconds = tuner.started.elapsed().as_secs_f64();
        if self.stages == 0 {
            tuner.context.observer.event(&TuningEvent::Started {
                entry: self.key.0,
                bindings: self.key.1.clone(),
                points: self.shapes.len(),
            });
        }
        self.search.plan(seismic::UnitPlan {
            settings: SEARCH_SETTINGS,
            min_sample_seconds: MIN_SAMPLE_SECONDS,
            start: self
                .case
                .search_starts(&ranged::EVERY_ROW, &tuner.charges.device(), &self.implementation, &self.statics, tuner.limits),
        });
        let cutoff = tuner.started + before;
        let searching = Instant::now();
        let performed = self
            .search
            .perform(
                &mut UnitPoints {
                    case: &self.case,
                    shapes: &self.shapes,
                    inputs: tuner.inputs(),
                    cases: &mut self.cases,
                },
                Some(cutoff),
            )
            .map_err(|error| unit_failure(&self.key, error))?;
        let searched = searching.elapsed();
        // A weight no built input binds leaves; one that a point of any
        // unit still binds stays shared.
        tuner.inputs().release_unheld();
        let room = tuner.room_now();
        tuner
            .memory
            .observe(&tuner.charges.device(), performed.memory.ledger_peak_bytes, room);
        self.resident_footprint = performed.memory.resident_footprint;
        // A promotion is published with the unit's record as it stands,
        // served from that instant. What a piece measures or
        // judges besides is the unit's in memory and published once, when
        // the optional work stops ([`SearchedUnit::settle`]): a search
        // abandoned before then leaves only provisional records, and the
        // next search of the unit searches it again.
        let publishing = Instant::now();
        if performed.promoted {
            tuner
                .publish(
                    &self.key,
                    false,
                    |_device, choice| {
                        validate_choice_with_offered::<T>(
                            &self.implementation,
                            choice,
                            &self.shapes,
                            &self.defaults,
                            &self.reference,
                        )
                    },
                    || self.search.terminal(),
                )
                .map_err(|error| unit_failure(&self.key, error))?;
        }
        let published = publishing.elapsed();
        self.spent += began.elapsed();
        self.stages += 1;
        tuner
            .context
            .observer
            .event(&TuningEvent::Stage(StageRecord {
                entry: self.key.0,
                bindings: self.key.1.clone(),
                statics: self.key.2.statics.clone(),
                share: self.share,
                stage: performed.stage,
                counts: Some(TuningCounts {
                    measured: self.search.standing().measured,
                    programs: self.search.standing().programs,
                }),
                priced_seconds: work.quote.priced.as_secs_f64(),
                unpriced: work.quote.unpriced,
                forecast_seconds: work.quote.forecast().map(|forecast| forecast.as_secs_f64()),
                began_seconds,
                actual_seconds: began.elapsed().as_secs_f64(),
                searching_seconds: searched.as_secs_f64(),
                interrupted: performed.interrupted,
                formed: self.formed.take(),
                spent: performed.spent,
                raises: performed.raises,
                publishing_seconds: published.as_secs_f64(),
                promoted: performed.promoted,
            }));
        Ok(self.search.longest_operation().max(published))
    }

    fn bound(&self) -> Option<Vec<(u64, u64)>> {
        self.search.bound()
    }

    fn built(&self) -> seismic::Quote {
        self.search.inputs_built()
    }

    /// The unit's inputs leave: the search's points give theirs up, the
    /// cases built for them are dropped, and the weights and shared planes
    /// nothing else binds leave with them.
    fn release(&mut self, tuner: &mut Tuner<'a>) {
        self.search.release(&mut UnitPoints {
            case: &self.case,
            shapes: &self.shapes,
            inputs: tuner.inputs(),
            cases: &mut self.cases,
        });
    }

    fn programs(&self) -> u64 {
        self.search.programs()
    }

    fn give_up(&mut self) {
        self.search.give_up_programs();
    }

    fn narrow(&mut self) -> bool {
        self.search.narrow()
    }

    /// What stopped the unit's search is the memory room: the tuner is
    /// told, so that the record settled when the optional work stops says
    /// so.
    fn refused_for_bytes(&mut self, tuner: &mut Tuner<'a>) {
        tuner.without_room.insert(self.key.clone());
    }

    fn largest_footprint(&self) -> Option<u64> {
        self.search.largest_footprint()
    }

    fn finish(&mut self, tuner: &mut Tuner<'a>) -> Result<(), CatalogFailure> {
        // The record published when the optional work stopped; for a unit
        // that owed no publication then, its record as it stands.
        let result = match self.settled.take() {
            Some(result) => result,
            None => {
                self.reweigh(&tuner.invocations.objective)?;
                self.search
                    .terminal_best()
                    .map_err(|error| unit_failure(&self.key, error))?
            }
        };
        let mut tuned = searched_entry(self.key.0, self.key.1.clone(), result, tuner.budget(), Instant::now());
        if tuner.without_room.contains(&self.key) {
            tuned.stop = Some(SearchStop::NoRoom);
        }
        tuned.seconds = self.spent.as_secs_f64();
        tuned.progress = Some(SearchProgress {
            share: self.share,
            stages: self.stages,
            standing: self.search.standing(),
        });
        tuner.finish(self.key.clone(), tuned);
        Ok(())
    }
}

/// Reference constants for physics-based per-launch service time estimates
/// before baseline measurements exist. Within each objective term, the
/// absolute scale cancels out in [`shares`], and once any unit is discovered
/// the estimates are calibrated to the device's measured timescale.
const LAUNCH_FLOOR_SECONDS: f64 = 10e-6;
const REF_BANDWIDTH_BPS: f64 = 1e11;
const REF_COMPUTE_FLOPS: f64 = 1e13;

/// Exact amortized stored bytes per logical element of `element`, derived from
/// its packed/dense representation geometry (including companion scale/min
/// planes and tiled row layouts).
fn element_bytes_per_element(element: Element) -> f64 {
    const PROBE_ROWS: u64 = 32;
    const PROBE_COLS: u64 = 2048;
    element
        .canonical_byte_len(&[PROBE_ROWS, PROBE_COLS])
        .map(|bytes| bytes as f64 / (PROBE_ROWS * PROBE_COLS) as f64)
        .unwrap_or_else(|_| {
            element
                .dtype()
                .map(|dt| f64::from(dt.bytes()))
                .unwrap_or(1.0)
        })
}

fn mean_element_bytes_per_element(elements: &[Element]) -> f64 {
    if elements.is_empty() {
        1.0
    } else {
        elements
            .iter()
            .map(|&element| element_bytes_per_element(element))
            .sum::<f64>()
            / elements.len() as f64
    }
}

/// Estimated `(bytes, flops)` of one launch at `point` from its typed [`UnitWork`].
fn estimated_point_work(work: &UnitWork, point: &PointShape) -> (f64, f64) {
    let m = point.rows.max(1) as f64;
    match work {
        UnitWork::Routed { work, weights } => {
            let e = work.experts as f64;
            let k = work.selected as f64;
            let p = work.projections as f64;
            let h = work.hidden as f64;
            let f = work.features as f64;
            let w_bpe = mean_element_bytes_per_element(weights);
            let active = if work.experts == 0 || work.selected == 0 {
                0.0
            } else {
                let prob = (k / e).min(1.0);
                let expected = if prob >= 1.0 {
                    e
                } else {
                    e * (1.0 - (1.0 - prob).powf(m))
                };
                expected.clamp(k.min(e), (m * k).min(e))
            };
            let bytes = p * active * h * f * w_bpe + m * k * (h + f) * 2.0;
            let flops = 2.0 * p * m * k * h * f;
            (bytes, flops)
        }
        UnitWork::AttentionCache {
            kv_heads,
            group_size,
            head_dim,
            kv_bytes_per_head_token,
        } => {
            let seq = point.sequences.max(1) as f64;
            let ctx = point.context.unwrap_or(0) as f64;
            let kv = (*kv_heads).max(1) as f64;
            let g = (*group_size).max(1) as f64;
            let d = (*head_dim).max(1) as f64;
            let bpt = (*kv_bytes_per_head_token).max(1) as f64;
            let heads = kv * g;
            let rows_per_seq = m / seq;
            let effective_ctx = ctx + 0.5 * rows_per_seq;
            let kv_bytes = kv * seq * effective_ctx * bpt;
            let q_bytes = m * heads * d * 2.0;
            let flops = 4.0 * m * heads * effective_ctx * d;
            (kv_bytes + q_bytes, flops)
        }
        UnitWork::Segments { k, g, segments } => {
            let k = (*k).max(1) as f64;
            let g = (*g).max(1) as f64;
            let n_total = segments.iter().map(|(n, _)| *n).sum::<u64>().max(1) as f64;
            let weight_bytes: f64 = segments
                .iter()
                .map(|&(n, w)| (n as f64) * k * element_bytes_per_element(w))
                .sum();
            let bytes = g * weight_bytes + m * g * (k + n_total) * 2.0;
            let flops = 2.0 * m * g * k * n_total;
            (bytes, flops)
        }
        UnitWork::Dense {
            rows,
            cols,
            groups,
            weights,
        } => {
            let r = (*rows).max(1) as f64;
            let c = (*cols).max(1) as f64;
            let g = (*groups).max(1) as f64;
            let p = weights.len().max(1) as f64;
            let weight_bytes: f64 = if weights.is_empty() {
                r * c
            } else {
                weights
                    .iter()
                    .map(|&w| r * c * element_bytes_per_element(w))
                    .sum()
            };
            let bytes = g * weight_bytes + m * g * (r + c) * 2.0;
            let flops = 2.0 * p * m * g * r * c;
            (bytes, flops)
        }
        UnitWork::MatrixState {
            heads,
            state_rows,
            state_cols,
            projection_width,
        } => {
            let seq = point.sequences.max(1) as f64;
            let h = (*heads).max(1) as f64;
            let r = (*state_rows).max(1) as f64;
            let c = (*state_cols).max(1) as f64;
            let pw = (*projection_width).max(1) as f64;
            let state_bytes = 2.0 * seq * h * r * c * 4.0;
            let io_bytes = m * pw * 4.0;
            let flops = 4.0 * m * h * r * c + 4.0 * m * pw;
            (state_bytes + io_bytes, flops)
        }
        UnitWork::Elementwise { width } => {
            let d = (*width).max(1) as f64;
            (m * d * 4.0, 4.0 * m * d)
        }
    }
}

/// Physics-based per-launch service time estimate from typed [`UnitWork`] and
/// point shape.
fn estimated_point_seconds(work: &UnitWork, point: &PointShape) -> f64 {
    let (bytes, flops) = estimated_point_work(work, point);
    LAUNCH_FLOOR_SECONDS + bytes / REF_BANDWIDTH_BPS + flops / REF_COMPUTE_FLOPS
}

/// A unit's time in each of the objective's `terms` at its defaults: at
/// every point whose time `seconds` gives, the point's launches of the term
/// times that time. A point not yet timed counts for nothing.
fn term_times(
    points: &[PointShape],
    terms: usize,
    seconds: impl Fn(&PointShape) -> Option<f64>,
) -> Vec<f64> {
    let mut times = vec![0.; terms];
    for point in points {
        if let Some(seconds) = seconds(point) {
            for (term, launches) in &point.terms {
                times[*term] += launches * seconds;
            }
        }
    }
    times
}

/// Each unit's measured baseline contribution to the relative-time
/// objective ([`workload`]): the weighted
/// mean over terms of the unit's fraction of the term's time at the
/// defaults, each unit's time in each term given (`times`).
fn shares(times: &[Vec<f64>], weights: &[f64]) -> Vec<f64> {
    let totals = (0..weights.len())
        .map(|term| times.iter().map(|unit| unit[term]).sum::<f64>())
        .collect::<Vec<_>>();
    times
        .iter()
        .map(|unit| {
            (0..weights.len())
                .filter(|term| totals[*term] > 0.)
                .map(|term| weights[term] * unit[term] / totals[term])
                .sum()
        })
        .collect()
}

/// One unit's built cases by point, kept from its census for its search,
/// and the point whose states are observed whole: the first built with
/// states, the cheapest, so the guard costs a short history.
struct UnitCases<C> {
    points: Vec<Option<Vec<C>>>,
    guard: Option<usize>,
}

/// A counted unit can form its canonical artifact without constructing inputs.
/// Type erasure keeps the prerequisite phase independent of another model walk;
/// the census recovers the original entry-specific search and cases afterward.
trait CanonicalUnit: std::any::Any {
    /// The compile of the unit's mandatory work, its canonical artifact,
    /// to run on any thread: units' canonical artifacts form concurrently.
    fn grounding(&mut self) -> Result<Option<seismic::Grounding>, TuneError>;
    /// The end of the unit's mandatory work: take what the compile formed
    /// and hand the canonical artifact to serving. The unit's record is
    /// legal from here on. Returns the longest operation it took.
    fn grounded(&mut self, grounded: Option<seismic::Grounded>) -> Result<Duration, TuneError>;
    /// The unit's record as it stands.
    fn record(&self) -> Result<TuningResult, TuneError>;
    /// Validate a record's choice against this unit's served contract before
    /// publishing it.
    fn validate_choice(&self, device: &Device, choice: &StoredChoice) -> Result<(), String>;
    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any>;
}

struct PreparedUnit<T: EntryTuning> {
    case: T,
    implementation: Rc<seismic::OnDevice>,
    logical_statics: BTreeMap<String, u64>,
    shapes: Vec<PointShape>,
    defaults: NativeSpecialization,
    reference: NativeSpecialization,
    search: Box<dyn EntrySearch<T::Entry>>,
    cases: UnitCases<T::Case>,
    /// What the unit's mandatory work took.
    mandatory: Duration,
}

impl<T: EntryTuning> CanonicalUnit for PreparedUnit<T> {
    fn grounding(&mut self) -> Result<Option<seismic::Grounding>, TuneError> {
        self.search.grounding(&mut CanonicalPoints {
            case: &self.case,
            shapes: &self.shapes,
        })
    }

    fn grounded(&mut self, grounded: Option<seismic::Grounded>) -> Result<Duration, TuneError> {
        let began = Instant::now();
        let formed = grounded
            .as_ref()
            .map_or(Duration::ZERO, seismic::Grounded::elapsed);
        self.search.grounded(grounded)?;
        self.mandatory = formed + began.elapsed();
        Ok(self.search.longest_operation())
    }

    fn record(&self) -> Result<TuningResult, TuneError> {
        self.search.terminal()
    }

    fn validate_choice(&self, _device: &Device, choice: &StoredChoice) -> Result<(), String> {
        validate_choice_with_offered::<T>(
            &self.implementation,
            choice,
            &self.shapes,
            &self.defaults,
            &self.reference,
        )
    }

    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any> {
        self
    }
}

/// Validate `choice` against `implementation`'s served contract, declared
/// canonical default and validation reference, and served shapes without
/// re-resolving the entry's device declaration from scratch.
fn validate_choice_with_offered<T: EntryTuning>(
    implementation: &seismic::OnDevice,
    choice: &StoredChoice,
    shapes: &[PointShape],
    defaults: &NativeSpecialization,
    reference: &NativeSpecialization,
) -> Result<(), String> {
    choice.validate_terminal(
        <T::Entry as seismic::Entry>::NAME,
        shapes,
        defaults,
        reference,
        |chosen| implementation.prepared(chosen.clone()).is_ok(),
    )
}

/// Validate `choice` against `case`'s served contract, declared canonical
/// default and validation reference, and served shapes — the single validation
/// gate shared by [`Tuner::publish`] (write path) and [`Tuner::stored`] (read
/// path).
#[cfg_attr(not(test), allow(dead_code))]
fn validate_choice<T: EntryTuning>(
    case: &T,
    device: &Device,
    choice: &StoredChoice,
    shapes: &[PointShape],
    defaults: &NativeSpecialization,
    reference: &NativeSpecialization,
) -> Result<(), String> {
    choice.validate_terminal(
        <T::Entry as seismic::Entry>::NAME,
        shapes,
        defaults,
        reference,
        |chosen| case.stored_valid(device, chosen),
    )
}

/// What one native implementation on a device is a function of: its entry,
/// the entry's element bindings and its static values.
type ImplementationKey = (
    &'static str,
    Vec<(&'static str, Element)>,
    NativeSpecialization,
);

/// What one device-offered native declaration is a function of on this tuner's
/// device: its entry and element bindings.
type OfferedKey = (&'static str, Vec<(&'static str, Element)>);

/// A unit's slot in the kernel cache: the cache, the unit's key, and the
/// valid choice stored under it with its evidence.
type StoredSlot<'c> = (
    &'c KernelCache,
    TuningCacheKey,
    Option<(StoredChoice, Receipt)>,
);

/// Resolves every native entry's specialization for the opened device:
/// static values, tuned parameters, and missing implementations. A first
/// load's tuning has a mandatory phase and an optional one. The mandatory
/// phase forms every searching unit's canonical artifact, hands it to
/// serving and publishes the unit's record with it: from then on every unit
/// serves a legal published choice, and a failure there is the only
/// preparation failure of tuning. The optional phase spends what is left of
/// the tuning budget by value ([`allocation`]): it starts only work whose
/// whole price fits what remains, runs it to its end, publishes a unit's
/// record when its served choice changes, and stops when nothing that fits
/// is left, publishing once more each record that changed since.
pub(crate) struct Tuner<'a> {
    /// What the tuning allocates through, on its device: the claim its
    /// preparation holds.
    charges: &'a seismic::Charges,
    context: TuningContext<'a>,
    limits: TuningLimits,
    weights: TuningWeights<'a>,
    invocations: super::specialization::InvocationDemand,
    noise: Noise,
    /// Tensors shared by the units of this tuning (history planes).
    shared: HashMap<String, Tensor>,
    phase: Phase<'a>,
    /// When counting began: the tuning clock. Metadata, canonical
    /// formation and all optional work are measured on it; the budget is
    /// counted from it. Counting forms nothing.
    started: Instant,
    /// This round has uncached units: it reports what became of its
    /// budget.
    first_load_search: bool,
    /// The searches the run makes, one after another on its clock, each
    /// within the tuning budget from when it begins
    /// ([`Self::next_search`]): the run's progress is over all of them.
    searches: u32,
    /// When the search under way ends on the tuning clock: the tuning
    /// budget from when it began, extended by mandatory formation (`census`).
    deadline: Duration,
    /// Optional absolute wall-clock cutoff (independent of `settings.budget`
    /// cache identity) used by multi-rank search so optional work takes the
    /// earlier of the local deadline and this outer cutoff, advanced by
    /// mandatory `census_elapsed` so mandatory formation never starves optional
    /// search.
    cutoff: Option<Instant>,
    /// Wall-clock time spent in mandatory formation (`census`) across rounds,
    /// excluded from the optional search budget and progress clock.
    census_elapsed: Duration,
    /// What became of the budget of the run's rounds that searched so far,
    /// reported once, when the run ends, however it ends (its `Drop`).
    spent: Option<BudgetReport>,
    /// Units a load found no stored record for and prepared at their
    /// canonical defaults.
    unprepared: usize,
    tuned: Vec<TunedEntry>,
    /// Every unit's served choice as it stands: its canonical default from
    /// the mandatory phase, replaced when a challenger is promoted.
    chosen: HashMap<TuningKey, NativeSpecialization>,
    /// The arithmetic values dependants were counted at from a choice this
    /// round's search may replace: the prerequisite, the parameter and its
    /// value ([`Self::following`], [`Self::stale`]).
    provisional: std::collections::HashSet<(TuningKey, String, u64)>,
    /// The digest of each native implementation a unit's key was formed
    /// with, by its entry, element bindings and static values
    /// ([`Self::implementation_digest`]).
    digests: std::cell::RefCell<HashMap<ImplementationKey, String>>,
    /// Each native entry's device-offered declaration cached for this tuner's
    /// device by `(entry, element_bindings)` so repeated `Count` / `Census` /
    /// `Searched` walks and `publish` / `stored` validation never re-resolve
    /// the same declaration from scratch.
    offered_cache: std::cell::RefCell<HashMap<OfferedKey, Rc<seismic::OnDevice>>>,
    /// What publishing a unit's record (deriving it and storing it) has
    /// taken in this load: the class a promotion's publication and each
    /// publication owed when the optional work stops are priced by.
    publishing: Rc<Cell<seismic::Observed>>,
    /// The longest single non-compile operation the load has completed: what
    /// an unpriced non-compile operation is held to ([`seismic::Quote::fits`]).
    longest: Duration,
    /// What the load's tuning has held on the device, for its report.
    memory: TuningMemory,
    /// The units whose next piece was refused for its bytes for good: their
    /// records state that stop ([`SearchStop::NoRoom`]).
    without_room: std::collections::HashSet<TuningKey>,
    /// What the platform lets the engine claim, read live: the bound of
    /// what the search holds. None for a tuner given no room, which bounds
    /// nothing.
    room: Option<&'a dyn TuningRoom>,
    /// Where each uncached unit's record is published.
    slots: HashMap<TuningKey, TuningCacheKey>,
    prepared: HashMap<TuningKey, Box<dyn CanonicalUnit>>,
    /// The threads everything of this preparation runs on off the device's
    /// thread.
    /// None once the search has ended: the walk that follows it compiles
    /// nothing a stored record does not serve, and holds no thread.
    staff: Option<Staff>,
}

/// One preparation's worker threads, lent to its device for as long as the
/// preparation's tuner lives: the canonical compiles of the mandatory
/// phase, the optional work's compiles and every source the device forms
/// run on these threads and no others. The tuner owns the concurrency of
/// the load's formation; the device and its toolchain start no thread per
/// compile. The threads are joined when the tuner is done.
struct Staff {
    device: Device,
    workers: Arc<seismic::Workers>,
}

/// One compile of the mandatory phase: a unit's canonical program (none
/// once formed), or an entry without tuning parameters that the load after
/// the search prepares.
enum Mandatory<'a> {
    Canonical(Option<seismic::Grounding>),
    Untuned(UntunedFormation<'a>),
    Import(super::import::ImportFormation<'a>),
}

/// What one compile of the mandatory phase formed: a unit's canonical
/// program, what forming an untuned entry took, or a formed import kernel.
enum MandatoryFormed {
    Canonical(Option<seismic::Grounded>),
    Untuned(Result<Duration, CatalogFailure>),
    Import(Result<(super::import::FormedImport, Duration), CatalogFailure>),
}

impl Staff {
    fn of(device: Device) -> Self {
        let workers = device.formation_workers();
        device.staff(Some(workers.clone()));
        Self { device, workers }
    }
}

impl Drop for Staff {
    fn drop(&mut self) {
        self.device.staff(None);
    }
}

/// The run ends with its tuner: what became of its budget is reported then,
/// whether the run concluded or failed; nothing when no round of it
/// searched.
impl Drop for Tuner<'_> {
    fn drop(&mut self) {
        if let Some(spent) = self.spent.take() {
            self.context.observer.event(&TuningEvent::Budget(spent));
        }
    }
}

impl<'a> Tuner<'a> {
    /// `fixed` with each arithmetic parameter of `implementation`
    /// (`NativeParameter::arithmetic`) at its value in the choice of the
    /// unit `prerequisite` as it stands: a dependant whose results carry its
    /// prerequisite's bits (a streamed layer's route, its resident route's)
    /// is fixed at the parameters that set them and searches the others,
    /// which its declaration holds to bit-identical results. A choice a
    /// search of this round may still replace (a count's or census's of a
    /// unit it searches) is recorded: if the search replaces it, another
    /// round counts the dependant at the replacement ([`Self::stale`]).
    pub(super) fn following(
        &mut self,
        prerequisite: &TuningKey,
        implementation: &NativeImplementation,
        fixed: NativeSpecialization,
    ) -> Result<NativeSpecialization, String> {
        let (choice, provisional) = match &self.phase {
            // A count or census holds the choices of the units it settled
            // (stored, pinned or mandatory) and earlier rounds decided; each
            // unit not yet chosen (counted, or deferred to a development
            // survey) stands at its canonical default.
            Phase::Count { canonical, .. } | Phase::Census { canonical, .. } => {
                match self.chosen.get(prerequisite) {
                    Some(choice) => (
                        Some(choice),
                        matches!(&self.phase, Phase::Census { launches, .. } if launches.contains_key(prerequisite)),
                    ),
                    None => (canonical.get(prerequisite), true),
                }
            }
            Phase::Searched | Phase::Serve(_) => (self.chosen.get(prerequisite), false),
        };
        let choice = choice.ok_or_else(|| {
            format!(
                "its prerequisite {} [{}] was not tuned before it",
                prerequisite.0, prerequisite.1
            )
        })?;
        let arithmetic = arithmetic_of(implementation, choice)
            .map_err(|name| format!("its prerequisite {} has no parameter `{name}`", prerequisite.0))?;
        if provisional {
            self.provisional.extend(
                arithmetic
                    .iter()
                    .map(|(name, value)| (prerequisite.clone(), name.clone(), *value)),
            );
        }
        Ok(arithmetic
            .into_iter()
            .fold(fixed, |fixed, (name, value)| fixed.with_param(name, value)))
    }

    /// Whether this round's search replaced a choice a dependant was
    /// counted at ([`Self::following`]): the dependant is then a unit at
    /// the replacement's values, which another round forms and searches
    /// ([`Self::recount`]).
    pub fn stale(&self) -> bool {
        self.provisional.iter().any(|(prerequisite, name, value)| {
            self.chosen
                .get(prerequisite)
                .and_then(|choice| choice.param(name))
                != Some(*value)
        })
    }

    /// Another round of the search, after a search that left a dependant
    /// stale ([`Self::stale`]): on the same tuning clock and budget, a count
    /// that opens only the units no round has decided, with every choice
    /// published so far. Ensures an additive bounded grace floor
    /// (`min(budget / 10, 6 s)`) remains on `self.deadline` when
    /// `self.budget() > 0` so Wave 1 can spend its full budget without
    /// starving stale dependants into unqualified `CanonicalFallback` in
    /// Wave 2 (any explicit outer `self.cutoff` still bounds
    /// `optional_search_budget`).
    pub fn recount(mut self) -> Self {
        self.enter_recount();
        self
    }

    pub fn enter_recount(&mut self) {
        let Phase::Searched = self.phase else {
            unreachable!("a round follows a search");
        };
        let min_recount = recount_grace_for(self.budget());
        if !min_recount.is_zero() {
            let floor = self.started.elapsed() + min_recount;
            if self.deadline < floor {
                self.deadline = floor;
            }
        }
        self.phase = Phase::Count {
            launches: HashMap::new(),
            searching: Vec::new(),
            canonical: HashMap::new(),
        };
        self.provisional.clear();
        self.staff = Some(Staff::of(self.charges.device()));
    }

    /// The run makes `searches` searches, the first this tuner's
    /// ([`Self::enter_next_search`]).
    pub fn searches(mut self, searches: u32) -> Self {
        self.searches = searches;
        self
    }

    /// The run's next search, after the last round of one: on the same
    /// tuning clock, a count that opens only the units no search has
    /// decided, within the tuning budget from now.
    pub fn enter_next_search(&mut self) {
        self.enter_recount();
        self.deadline = self.started.elapsed() + self.budget();
    }

    pub(super) fn device(&self) -> Device {
        self.charges.device()
    }

    /// The effective served row range for a base (unranged) tuning key: the
    /// union of every caller sharing `base_key` collected during the
    /// served-range walk, unioned with `served` so a caller's own reachable
    /// domain is never shrunk.
    pub(super) fn effective_served(&self, base_key: &DemandKey, served: Range<u64>) -> Range<u64> {
        match self.invocations.served_rows.get(base_key) {
            Some(unioned) => ranged::union_range(unioned.clone(), served),
            None => served,
        }
    }
    fn budget(&self) -> Duration {
        self.context.settings.budget
    }
    /// The room `unit`'s next piece was refused for its bytes for good in,
    /// as it stands now: when the refusal is made, with nothing in flight,
    /// the pages tuning freed returned, and nothing left that another unit
    /// could give up for the piece, or at the ending. Each bounded domain
    /// is stated with what the piece was taken to add to it.
    fn no_room(&self, unit: &Box<dyn SearchedUnit<'a> + 'a>) -> NoRoom {
        use allocation::Unit as _;
        let room = |domain, ceiling: Option<u64>, held: Option<u64>, footprint: u64| {
            let (ceiling, held) = ceiling.zip(held)?;
            Some(Room {
                domain,
                ceiling_bytes: ceiling,
                held_bytes: held,
                footprint_bytes: footprint,
                lacking_bytes: held.saturating_add(footprint).saturating_sub(ceiling),
            })
        };
        // What the piece is taken to add where the device allocates: its
        // footprint, an unpriced part at the most a piece of its unit's
        // operations has added.
        let charged = unit
            .next()
            .expect("a unit refused for its bytes offers a piece")
            .footprint
            .forecast(unit.largest_footprint());
        // And on the host: the most a piece of its unit has added, with
        // what its compile holds on each of its threads. The footprint's
        // room is bounded only where host RAM's ceiling is shared, so all of
        // that compile takes of it beside the piece's footprint, which
        // already counts its host bytes.
        let compile = unit.forming().map_or(0, |forming| {
            self.memory
                .compile_host_bytes
                .saturating_mul(seismic::Forming::threads(&forming) as u64)
        });
        let host = unit
            .host_footprint(self)
            .unwrap_or(0)
            .saturating_add(compile);
        let domains = [
            room(
                "device",
                self.memory.ceiling_bytes,
                Some(self.memory.held(&self.charges.device())),
                charged,
            ),
            room(
                "footprint",
                self.memory.footprint_ceiling_bytes,
                self.memory.held_whole(&self.charges.device()),
                charged.saturating_add(compile),
            ),
            room(
                "host",
                self.memory.host_ceiling_bytes,
                self.memory.host_grown(),
                host,
            ),
        ];
        NoRoom {
            domains: domains.into_iter().flatten().collect(),
            unplanned_holders: crate::planning::HostPeak::UNPLANNED,
        }
    }

    /// The preparation's worker threads, which it has until its search
    /// ends.
    fn workers(&self) -> Arc<seismic::Workers> {
        self.staff
            .as_ref()
            .expect("the mandatory phase and the search run before the tuner's threads are joined")
            .workers
            .clone()
    }

    /// A tuner that counts the units of a walk: the first phase of a
    /// search.
    pub fn count(
        charges: &'a seismic::Charges,
        context: TuningContext<'a>,
        limits: TuningLimits,
        weights: TuningWeights<'a>,
        invocations: super::specialization::InvocationDemand,
    ) -> Self {
        Self::in_phase(
            charges,
            context,
            limits,
            weights,
            invocations,
            Phase::Count {
                launches: HashMap::new(),
                searching: Vec::new(),
                canonical: HashMap::new(),
            },
        )
    }

    /// A load's tuner: its one walk reads the stored records and prepares
    /// their choices. `unprepared` is what it does at a unit without a
    /// record. Under fresh tuning ([`TuningSettings::fresh`]) a load that
    /// reports reads no stored record, so every unit is one without: the
    /// search its host then runs replaces them all. The load that serves
    /// defaults reads whatever is stored: it comes after that search.
    pub fn serve(
        charges: &'a seismic::Charges,
        context: TuningContext<'a>,
        limits: TuningLimits,
        weights: TuningWeights<'a>,
        invocations: super::specialization::InvocationDemand,
        unprepared: UnpreparedUnits,
    ) -> Self {
        Self::in_phase(
            charges,
            TuningContext {
                settings: TuningSettings {
                    fresh: context.settings.fresh && unprepared == UnpreparedUnits::Report,
                    ..context.settings
                },
                ..context
            },
            limits,
            weights,
            invocations,
            Phase::Serve(unprepared),
        )
    }

    fn in_phase(
        charges: &'a seismic::Charges,
        context: TuningContext<'a>,
        limits: TuningLimits,
        weights: TuningWeights<'a>,
        invocations: super::specialization::InvocationDemand,
        phase: Phase<'a>,
    ) -> Self {
        Self {
            charges,
            context,
            limits,
            weights,
            invocations,
            noise: Noise::default(),
            shared: HashMap::new(),
            unprepared: 0,
            started: Instant::now(),
            first_load_search: false,
            searches: 1,
            deadline: context.settings.budget,
            cutoff: None,
            census_elapsed: Duration::ZERO,
            spent: None,
            tuned: Vec::new(),
            chosen: HashMap::new(),
            provisional: std::collections::HashSet::new(),
            digests: std::cell::RefCell::new(HashMap::new()),
            offered_cache: std::cell::RefCell::new(HashMap::new()),
            publishing: Rc::new(Cell::new(seismic::Observed::default())),
            longest: Duration::ZERO,
            // What a search's process holds is counted from here, where
            // its tuner is made, not from its mandatory phase: counting
            // the units and opening their searches grows the process too
            // (116 MB before the mandatory phase of one Gemma 4 E2B search
            // on CUDA), and the room it is held to was observed at the
            // same place, its device just opened.
            memory: match &phase {
                Phase::Serve(_) => TuningMemory::default(),
                Phase::Count { .. } | Phase::Census { .. } | Phase::Searched => {
                    let began = seismic::ProcessMemory::read();
                    TuningMemory {
                        process_began_bytes: began.footprint_bytes,
                        breakdown_began: began,
                        breakdown_peak: began,
                        ..TuningMemory::default()
                    }
                }
            },
            without_room: std::collections::HashSet::new(),
            room: None,
            slots: HashMap::new(),
            prepared: HashMap::new(),
            // A search's compiles run on its own threads. A load's walk
            // forms its chosen kernels as it always has, after a search's
            // threads were joined: on none.
            staff: match phase {
                Phase::Serve(_) => None,
                Phase::Count { .. } | Phase::Census { .. } | Phase::Searched => {
                    Some(Staff::of(charges.device()))
                }
            },
            phase,
        }
    }

    /// Units this load found no stored record for and prepared at their
    /// canonical defaults.
    pub fn unprepared(&self) -> usize {
        self.unprepared
    }

    /// Hold the search to `room`.
    pub fn held_to(mut self, room: Option<&'a dyn TuningRoom>) -> Self {
        self.room = room;
        self
    }

    /// Cap optional search admission at the absolute wall-clock `cutoff`
    /// independently of `settings.budget` (which remains part of cache-key
    /// identity). Mandatory census still finishes and excludes `census_elapsed`
    /// from both `self.deadline` and `cutoff`; optional work takes the earlier
    /// of the shifted `self.deadline` and shifted `cutoff`.
    pub(crate) fn with_cutoff(mut self, cutoff: Instant) -> Self {
        self.cutoff = Some(cutoff);
        self
    }

    /// The room the search is held to, read now; none without a room.
    fn room_now(&self) -> Option<RoomNow> {
        self.room.map(|room| room.now(&self.charges.device()))
    }

    /// Publish a unit's record as it stands: derive it (`record`), enforce the
    /// single terminal-choice contract (`validate`) before persisting anything
    /// to disk or serving its choice, store it where a later load reads it, and
    /// serve its choice. The whole is one observation of the publication class.
    /// Returns the record. A record published before the unit's optional work
    /// stopped is stored provisional: a search abandoned then leaves nothing a
    /// later search takes for the unit's choice, so that search searches the
    /// unit again. What fails the record, its contract, or its storing fails
    /// the unit, as its reason, without writing an unloadable record to the
    /// cache.
    fn publish(
        &mut self,
        key: &TuningKey,
        settled: bool,
        validate: impl FnOnce(&Device, &StoredChoice) -> Result<(), String>,
        record: impl FnOnce() -> Result<TuningResult, TuneError>,
    ) -> Result<TuningResult, String> {
        let began = Instant::now();
        let result = record().map_err(|error| error.to_string())?;
        let choice = StoredChoice::of(&result, self.budget());
        let choice = if self.without_room.contains(key) {
            choice.without_room()
        } else {
            choice
        };
        let choice = if settled { choice } else { choice.provisional() };
        validate(&self.charges.device(), &choice)?;
        if let (Some(cache), Some(slot)) = (self.context.cache, self.slots.get(key)) {
            cache.store_tuning(slot, &choice, &result)?;
        }
        self.chosen
            .insert(key.clone(), result.overall.specialization());
        let elapsed = began.elapsed();
        let mut publishing = self.publishing.get();
        publishing.observe(elapsed.as_secs_f64());
        self.publishing.set(publishing);
        self.longest = self.longest.max(elapsed);
        Ok(result)
    }

    /// The mandatory phase: form every searching unit's canonical
    /// artifact, hand it to serving and publish the unit's record with it,
    /// before any input is built or anything optional is started, and form
    /// the count's entries without tuning parameters (`untuned`) beside
    /// them, for the load that follows. From here every unit serves a legal
    /// published choice; a failure here is the only preparation failure of
    /// tuning.
    pub fn census(mut self, untuned: UntunedEntries<'a>) -> Result<Self, CatalogFailure> {
        self.enter_census(untuned)?;
        Ok(self)
    }

    pub fn enter_census(&mut self, untuned: UntunedEntries<'a>) -> Result<(), CatalogFailure> {
        self.enter_census_with_imports(untuned, super::import::DeferredImports::default())
    }

    pub(in crate::native) fn enter_census_with_imports(
        &mut self,
        untuned: UntunedEntries<'a>,
        imports: super::import::DeferredImports<'a>,
    ) -> Result<(), CatalogFailure> {
        let census_started = Instant::now();
        let Phase::Count {
            launches,
            searching,
            canonical,
        } = std::mem::replace(&mut self.phase, Phase::Searched)
        else {
            unreachable!("a census follows the count");
        };
        self.memory.began_bytes = allocated(&self.charges.device());
        self.memory.device_separate = device_separate(&self.charges.device());
        // The search holds no more than the platform lets the engine claim
        // ([`TuningRoom`]). Where the device's memory is the host's, its
        // charges and the process's footprint are one domain under one
        // ceiling; where it is apart, host RAM is a second domain with the
        // platform's own room.
        if let Some(room) = self.room_now() {
            self.memory.read_room(&self.charges.device(), room);
        }
        // The units' canonical programs, the untuned entries, and deferred
        // import kernels compile together on the load's worker threads: a
        // compile needs nothing of another or of the device's queue. Units
        // that share one canonical program (e.g. ranged row bands of one
        // entry) compile it once on the worker pool; duplicates then reuse
        // the live compiled program without blocking worker threads on the
        // store claim or inflating compile time.
        let began = self.started.elapsed();
        let untuned_programs = untuned.len();
        let import_programs = imports.len();
        let mut seen_canonical = std::collections::HashSet::<seismic::GroundingKey>::new();
        let mut primary_indices = Vec::with_capacity(searching.len());
        let mut primary_groundings =
            Vec::with_capacity(searching.len() + untuned_programs + import_programs);
        let mut duplicate_groundings = Vec::<(usize, seismic::Grounding)>::new();
        for (index, key) in searching.iter().enumerate() {
            let grounding = self
                .prepared
                .get_mut(key)
                .expect("counted unit has its opened search")
                .grounding()
                .map_err(|error| unit_failure(key, error))?;
            match grounding {
                Some(grounding) if !seen_canonical.insert(grounding.canonical_key()) => {
                    duplicate_groundings.push((index, grounding));
                }
                grounding => {
                    primary_indices.push(index);
                    primary_groundings
                        .push(std::sync::Mutex::new(Some(Mandatory::Canonical(grounding))));
                }
            }
        }
        let primary_canonical_len = primary_groundings.len();
        primary_groundings.extend(
            untuned
                .into_formations()
                .into_iter()
                .map(|formation| std::sync::Mutex::new(Some(Mandatory::Untuned(formation)))),
        );
        let after_untuned_len = primary_groundings.len();
        primary_groundings.extend(
            imports
                .into_formations()
                .into_iter()
                .map(|formation| std::sync::Mutex::new(Some(Mandatory::Import(formation)))),
        );
        let groundings = primary_groundings;
        let workers = self.workers();
        let ground = |compile: &std::sync::Mutex<Option<Mandatory<'a>>>| match compile
            .lock()
            .expect("a mandatory compile is taken once")
            .take()
            .expect("a mandatory compile is formed once")
        {
            Mandatory::Canonical(grounding) => {
                MandatoryFormed::Canonical(grounding.map(seismic::Grounding::run))
            }
            Mandatory::Untuned(formation) => {
                let began = Instant::now();
                let formed = formation();
                MandatoryFormed::Untuned(formed.map(|()| began.elapsed()))
            }
            Mandatory::Import(formation) => {
                let began = Instant::now();
                let formed = formation();
                MandatoryFormed::Import(formed.map(|kernel| (kernel, began.elapsed())))
            }
        };
        // Without a host ceiling the canonical compiles all run at once.
        // Where the host has a ceiling of its own they run in waves. A
        // compile's memory is not known before one has run, and one unit's
        // compile says little of another's (the first of one Qwen3.5-4B
        // search held 10 MB, and the twenty-two threads then run at once
        // on that price held 25 MB each and took the process 104 MB past
        // its ceiling): so a wave runs at once as many as the host's room
        // affords at the most a thread's compile has been seen to hold,
        // and never more than have been observed so far. One runs alone,
        // then as many as have run, and the price each wave is admitted on
        // is the most seen over at least as many compiles as it starts.
        // What a wave freed is returned before the next reads its room, so
        // that room is what its compiles left held, as measured.
        let total_groundings = groundings.len();
        if total_groundings > 0 {
            self.context.observer.event(&TuningEvent::Compiling {
                completed: 0,
                total: total_groundings,
            });
        }
        let mut grounded = Vec::with_capacity(total_groundings);
        if self.room.is_none() {
            let chunk_size = (workers.width() + 1).max(4);
            for chunk in groundings.chunks(chunk_size) {
                grounded.extend(workers.each(chunk, ground));
                self.context.observer.event(&TuningEvent::Compiling {
                    completed: grounded.len(),
                    total: total_groundings,
                });
            }
        }
        while grounded.len() < groundings.len() {
            let observed = grounded.len();
            let threads = self
                .memory
                .compile_threads(&self.charges.device(), self.room_now())
                .map_or(1, |threads| threads.max(1))
                .min(observed.max(1))
                .min(groundings.len() - observed);
            let narrowed = workers.narrowed(threads);
            // The host's room as the wave began, and its lowest as each of
            // the wave's compiles ended: what the compiles held wherever it
            // lies, a toolchain's compiler service apart from this process
            // among it.
            let before = host_room();
            let lowest = std::sync::atomic::AtomicU64::new(u64::MAX);
            let ground = |compile: &std::sync::Mutex<Option<Mandatory<'a>>>| {
                let formed = ground(compile);
                lowest.fetch_min(host_room(), std::sync::atomic::Ordering::Relaxed);
                formed
            };
            grounded.extend(workers.each(&groundings[observed..observed + threads], ground));
            drop(narrowed);
            let lowest = Some(lowest.into_inner()).filter(|lowest| *lowest != u64::MAX);
            if let Some(held) = compile_wave_price(before, lowest, threads) {
                self.memory.price_compiles(held);
            }
            self.memory.return_freed_pages();
            self.context.observer.event(&TuningEvent::Compiling {
                completed: grounded.len(),
                total: total_groundings,
            });
        }
        // What the optional work is admitted against is what is held, as
        // measured, and what the mandatory phase left is stated.
        if self.room.is_some() {
            self.memory.host_mandatory_bytes = self.memory.host_grown();
        }
        let formed_imports = grounded.split_off(after_untuned_len);
        let untuned = grounded.split_off(primary_canonical_len);
        // Reassemble canonical results in `searching` order; duplicate units
        // hit the live compiled program held by their primary `Grounded`.
        let mut by_unit: Vec<Option<MandatoryFormed>> = (0..searching.len()).map(|_| None).collect();
        for (index, formed) in primary_indices.into_iter().zip(grounded) {
            by_unit[index] = Some(formed);
        }
        for (index, grounding) in duplicate_groundings {
            by_unit[index] = Some(MandatoryFormed::Canonical(Some(grounding.run())));
        }
        let grounded: Vec<MandatoryFormed> = by_unit
            .into_iter()
            .map(|formed| formed.expect("every searching unit was grounded"))
            .collect();
        let mut untuned_forming = Duration::ZERO;
        for formed in untuned {
            let MandatoryFormed::Untuned(formed) = formed else {
                unreachable!("the untuned compiles follow the canonical ones");
            };
            untuned_forming += formed?;
        }
        if import_programs > 0 || !self.weights.has_imports() {
            let mut import_kernels = super::ImportKernels::default();
            for formed in formed_imports {
                let MandatoryFormed::Import(formed) = formed else {
                    unreachable!("the import compiles follow the untuned ones");
                };
                let (kernel, elapsed) = formed?;
                import_kernels.insert_formed(kernel);
                untuned_forming += elapsed;
            }
            self.weights.install_imports(import_kernels);
        }
        let total_untuned_programs = untuned_programs + import_programs;
        if total_untuned_programs > 0 {
            self.context.observer.event(&TuningEvent::Untuned {
                programs: total_untuned_programs,
                forming_seconds: untuned_forming.as_secs_f64(),
            });
        }
        for (key, grounded) in searching.iter().zip(grounded) {
            let MandatoryFormed::Canonical(grounded) = grounded else {
                unreachable!("the canonical compiles come first");
            };
            let forming = Instant::now();
            let formed = grounded
                .as_ref()
                .map_or(Duration::ZERO, seismic::Grounded::elapsed);
            let mut unit = self
                .prepared
                .remove(key)
                .expect("counted unit has its opened search");
            let _ = unit
                .grounded(grounded)
                .map_err(|error| unit_failure(key, error))?;
            let forming = formed + forming.elapsed();
            let publishing = Instant::now();
            self.publish(
                key,
                false,
                |device, choice| unit.validate_choice(device, choice),
                || unit.record(),
            )
            .map_err(|error| unit_failure(key, error))?;
            let publishing = publishing.elapsed();
            self.prepared.insert(key.clone(), unit);
            self.context.observer.event(&TuningEvent::Mandatory {
                entry: key.0,
                bindings: key.1.clone(),
                began_seconds: began.as_secs_f64(),
                forming_seconds: forming.as_secs_f64(),
                publishing_seconds: publishing.as_secs_f64(),
            });
        }
        let launches = searching
            .into_iter()
            .map(|key| {
                let count = launches[&key];
                (key, count)
            })
            .collect::<HashMap<_, _>>();
        self.memory.mandatory_bytes = allocated(&self.charges.device());
        self.memory.peak_bytes = self.memory.peak_bytes.max(self.memory.mandatory_bytes);
        let searches = !launches.is_empty();
        self.first_load_search = searches;
        self.phase = Phase::Census {
            launches,
            canonical,
            units: Vec::new(),
        };
        let census_elapsed = census_started.elapsed();
        self.census_elapsed += census_elapsed;
        advance_budgets_by_census(&mut self.deadline, &mut self.cutoff, census_elapsed);
        // Mandatory canonical + untuned formation runs in parallel waves under
        // high compiler contention; reset toolchain compile observations so
        // optional challenger search prices compiles cleanly from its own work.
        self.charges.device().reset_compile_pricing();
        if searches {
            self.report_progress();
        }
        Ok(())
    }

    /// The optional phase: spend what is left of the tuning budget on the
    /// units' work by value ([`allocation`]), then report every unit's
    /// record and what became of the budget. Nothing walks after it: the
    /// records are published, and a load reads them.
    pub fn search(mut self) -> Result<Self, CatalogFailure> {
        self.run_search()?;
        Ok(self)
    }

    pub fn run_search(&mut self) -> Result<(), CatalogFailure> {
        let Phase::Census { mut units, .. } = std::mem::replace(&mut self.phase, Phase::Searched)
        else {
            unreachable!("a search follows the census");
        };
        let clock = Elapsed(self.started);
        let budget = optional_search_budget(self.started, self.deadline, self.cutoff);
        let indices = units
            .iter()
            .enumerate()
            .map(|(index, unit)| (unit.key().clone(), index))
            .collect::<HashMap<_, _>>();
        for unit in &mut units {
            let mut prerequisites = Vec::new();
            for key in unit.dependency_keys() {
                match indices.get(&key) {
                    Some(index) => prerequisites.push(*index),
                    // A prerequisite without optional work: its choice is
                    // final already.
                    None if self.chosen.contains_key(&key) => {}
                    None => {
                        return Err(unit_failure(
                            unit.key(),
                            format!("missing canonical prerequisite {} [{}]", key.0, key.1),
                        ));
                    }
                }
            }
            unit.set_prerequisites(prerequisites);
        }
        // A finite prerequisite graph must be acyclic before any unit seals.
        let mut pending = (0..units.len()).collect::<std::collections::HashSet<_>>();
        loop {
            let ready = pending
                .iter()
                .copied()
                .filter(|index| {
                    units[*index]
                        .prerequisites()
                        .iter()
                        .all(|dependency| !pending.contains(dependency))
                })
                .collect::<Vec<_>>();
            if ready.is_empty() {
                break;
            }
            for index in ready {
                pending.remove(&index);
            }
        }
        if let Some(&index) = pending.iter().min() {
            return Err(unit_failure(
                units[index].key(),
                "cyclic canonical prerequisites",
            ));
        }
        let longest = self.longest;
        // Mandatory census compiles run in parallel waves under heavy compiler
        // contention (e.g. 10-27 s outliers on Metal/NVRTC) and are excluded
        // from optional search's budget; do not seed optional compile bounds
        // with those outliers.
        let longest_compile = Duration::ZERO;
        // The pieces' compiles run on the load's worker threads while the
        // device measures; each started runs to its end.
        let mut threads = allocation::Threads::new(
            self.workers(),
            seismic::Forming::run,
            seismic::Forming::threads,
            self.memory.compile_host_bytes,
        );
        let (report, outcome) = allocation::allocate(
            &mut units,
            self,
            &clock,
            &mut threads,
            budget,
            longest,
            longest_compile,
        );
        self.memory.compile_host_bytes = self
            .memory
            .compile_host_bytes
            .max(allocation::Workers::compile_host(&threads));
        self.memory
            .mispriced
            .extend(
                threads
                    .mispriced()
                    .iter()
                    .map(|(priced, added)| Mispricing {
                        kind: "compile".into(),
                        priced_bytes: *priced,
                        added_bytes: *added,
                    }),
            );
        drop(threads);
        self.memory.ended_bytes = allocated(&self.charges.device());
        let ended = self.memory.ended_bytes;
        let room = self.room_now();
        self.memory.observe(&self.charges.device(), ended, room);
        self.memory.process_peak_bytes = process_peak_bytes();
        // Every unit reports its record as the allocator left it published,
        // whatever became of the work: each has served a published legal
        // choice throughout.
        let reported = units.iter_mut().try_for_each(|unit| unit.finish(self));
        let refused = report
            .refused
            .iter()
            .map(|refused| {
                let key = units[refused.unit].key();
                RefusedOffer {
                    unit: format!("{} [{}]", key.0, key.1),
                    stage: refused.stage,
                    priced_seconds: refused.quote.priced.as_secs_f64(),
                    unpriced_operations: refused.quote.unpriced,
                    footprint_bytes: refused.footprint.priced,
                    unpriced_footprints: refused.footprint.unpriced,
                    reason: match refused.refusal {
                        allocation::Refusal::Seconds => "seconds",
                        allocation::Refusal::Bytes => "bytes",
                    },
                    largest_bytes: refused.largest,
                    free_bytes: refused.starved.and_then(|starved| starved.free),
                    given_up_bytes: refused.starved.map(|starved| starved.given_up),
                }
            })
            .collect();
        let released = report
            .released
            .iter()
            .map(|released| ReleasedInputs {
                unit: unit_name(units[released.unit].key()),
                began_seconds: released.began.as_secs_f64(),
                claimed_bytes: released.claimed,
                free_before_bytes: released.free.map(|(before, _)| before),
                free_after_bytes: released.free.map(|(_, after)| after),
            })
            .collect();
        let abandoned = report
            .abandoned
            .iter()
            .map(|abandoned| AbandonedPiece {
                unit: unit_name(units[abandoned.unit].key()),
                stage: abandoned.stage,
                priced_seconds: abandoned.quote.priced.as_secs_f64(),
                unpriced_operations: abandoned.quote.unpriced,
                began_seconds: abandoned.began.as_secs_f64(),
                formed_seconds: abandoned.formed.as_secs_f64(),
            })
            .collect();
        // Tuning is over: what its units still hold is released and the
        // pages it freed are returned, and the report that follows states
        // the process's memory before and after.
        self.memory.breakdown_ended = seismic::ProcessMemory::read();
        drop(units);
        // What the tuner itself held for its units' work goes with them:
        // the opened search of a unit no walk reached, the weights and
        // shared planes no input binds any more, and the activation pools
        // the inputs were windows of.
        self.prepared.clear();
        self.inputs().release_unheld();
        self.noise = Noise::default();
        // Its threads go too, joined: what a thread freed is the
        // allocator's to keep for that thread while it lives.
        self.staff = None;
        self.memory.return_freed_pages();
        self.memory.breakdown_returned = seismic::ProcessMemory::read();
        if self.first_load_search {
            let searched = BudgetReport {
                budget_seconds: budget.as_secs_f64(),
                used_seconds: report.ended.as_secs_f64(),
                settling_seconds: report.settling.as_secs_f64(),
                unused_seconds: report.unused().as_secs_f64(),
                overrun_seconds: report.overrun().as_secs_f64(),
                stages: report.admitted.len(),
                refused,
                abandoned,
                released,
                ending: EndingReport {
                    began_seconds: report.ending.began.as_secs_f64(),
                    held_seconds: report.ending.held.as_secs_f64(),
                    passes: report.ending.passes,
                    deciding_seconds: report.ending.deciding.as_secs_f64(),
                    narrowed: report.ending.narrowed,
                    narrowing_seconds: report.ending.narrowing.as_secs_f64(),
                    released: report.ending.released,
                    releasing_seconds: report.ending.releasing.as_secs_f64(),
                    draining_seconds: report.ending.draining.as_secs_f64(),
                },
                memory: self.memory.clone(),
            };
            self.spent = Some(match self.spent.take() {
                Some(spent) => spent.then(searched),
                None => searched,
            });
        }
        outcome.and(reported)?;
        Ok(())
    }

    /// What a case builds its points' inputs from.
    fn inputs(&mut self) -> TuningInputs<'_, 'a> {
        TuningInputs {
            model: self.model(),
            charges: self.charges,
            weights: &mut self.weights,
            noise: &self.noise,
            shared: &mut self.shared,
        }
    }

    /// Report the tuning time spent so far, of the run's: the tuning budget
    /// of each of its searches.
    fn report_progress(&self) {
        let total = (self.budget() * self.searches).as_millis() as usize;
        self.context.observer.event(&TuningEvent::Progress {
            completed: (self
                .started
                .elapsed()
                .saturating_sub(self.census_elapsed)
                .as_millis() as usize)
                .min(total),
            total,
        });
    }

    /// The walk or the search is over: its units' outcomes, with nothing
    /// else of the tuner left in the process. A search ends its process, so
    /// what it freed needs no returning here; a load's walk searched
    /// nothing.
    pub fn conclude(mut self) -> Vec<TunedEntry> {
        std::mem::take(&mut self.tuned)
    }

    /// The unit's tuning points, ascending in cost.
    fn shapes<T: EntryTuning>(
        &self,
        case: &T,
        key: &TuningKey,
        statics: &NativeSpecialization,
    ) -> Result<Vec<PointShape>, CatalogFailure> {
        let mut shapes = case.points(self.limits);
        // A unit's launches are its entry's at its static values, whatever
        // parameters it is fixed at: the demand walk, which reads no
        // choice, collects them so.
        let supplied = self
            .invocations
            .units
            .get(&(key.0, key.1.clone(), statics.statics().clone()))
            .ok_or_else(|| unit_failure(key, "graph invocation demand is missing"))?;
        apply_invocation_counts(&mut shapes, supplied, &self.invocations.objective);
        shapes.sort_by(|left, right| left.cost().total_cmp(&right.cost()));
        Ok(shapes)
    }

    /// Resolve `case`'s device-offered declaration once per `(entry, elements)`
    /// for this tuner's device.
    fn offered_for<T: EntryTuning>(&self, case: &T) -> Result<Rc<seismic::OnDevice>, String> {
        let key = (
            <T::Entry as seismic::Entry>::NAME,
            case.entry().elements().to_vec(),
        );
        if let Some(cached) = self.offered_cache.borrow().get(&key) {
            return Ok(Rc::clone(cached));
        }
        let resolved = Rc::new(offered(case, &self.charges.device())?);
        self.offered_cache
            .borrow_mut()
            .insert(key, Rc::clone(&resolved));
        Ok(resolved)
    }

    /// Tune `case` over its implementation's declared domain at `statics`
    /// and return the chosen configuration. An entry already tuned with the
    /// same bindings and static values reuses that result; a stored result
    /// of the same key is used without tuning. The count returns the
    /// defaults.
    pub fn tune<T: EntryTuning>(
        &mut self,
        case: &T,
        implementation: &NativeImplementation,
        statics: &NativeSpecialization,
    ) -> Result<NativeSpecialization, CatalogFailure> {
        let entry = <T::Entry as seismic::Entry>::NAME;
        let bindings = case.bindings();
        let key = unit_key(entry, bindings.clone(), statics);
        // Fast-path already-decided or already-counted units before repeating
        // declaration admission, default/reference walks, and shape sorting
        // across repeated model layers.
        match &mut self.phase {
            Phase::Serve(_) | Phase::Searched => {
                if let Some(chosen) = self.chosen.get(&key) {
                    return Ok(chosen.clone());
                }
            }
            Phase::Count {
                launches,
                canonical,
                ..
            } => {
                if let Some(count) = launches.get_mut(&key) {
                    *count += case.launches();
                    if let Some(cached) = canonical.get(&key).or_else(|| self.chosen.get(&key)) {
                        return Ok(cached.clone());
                    }
                }
            }
            Phase::Census {
                launches,
                units,
                canonical,
            } => {
                if !launches.contains_key(&key)
                    || units.iter().any(|unit| *unit.key() == key)
                {
                    if let Some(cached) = self.chosen.get(&key).or_else(|| canonical.get(&key)) {
                        return Ok(cached.clone());
                    }
                }
            }
        }
        let failure = |outcome: String| CatalogFailure::Tuning {
            entry,
            bindings: bindings.clone(),
            outcome,
        };
        // The implementation as the device offers it, bound once for the
        // unit, and its canonical default, as a stored fallback holds it.
        // `default_specialization` checks admissibility directly (returning
        // `Inadmissible` when no configuration is admitted at `statics`), and
        // `reference_specialization` only differs when a parameter declares a
        // distinct `reference`.
        let offered = self.offered_for(case).map_err(failure)?;
        let _ = implementation;
        let defaults = offered
            .default_specialization(statics)
            .map_err(|error| failure(format!("the device offers no default at these statics: {error}")))?;
        let reference = if offered.has_distinct_reference() {
            offered
                .reference_specialization(statics)
                .map_err(|error| failure(format!("the device offers no reference at these statics: {error}")))?
        } else {
            defaults.clone()
        };
        let shapes = self.shapes(case, &key, statics)?;
        if shapes.is_empty() {
            return Err(failure("the engine's bounds admit no tuning point".into()));
        }
        match self.phase {
            Phase::Count { .. } => {
                self.count_unit(case, offered, statics, key, &shapes, &defaults, &reference)
            }
            Phase::Census { .. } => self.census_unit(case, offered, statics, key, shapes),
            // The search is over: the unit's published choice is read, and
            // nothing is prepared.
            Phase::Searched => self.searched_unit(case, statics, key, shapes, &defaults, &reference),
            Phase::Serve(_) => self
                .served_unit(case, &offered, statics, key, shapes, &defaults, &reference)
                .map(Some),
        }
        .map(|chosen| chosen.unwrap_or(defaults))
    }

    /// Count one unit: its launches per step, and whether it will search.
    /// `offered` is its implementation as the device offers it
    /// ([`Self::offered_for`]), `defaults` that implementation's default.
    fn count_unit<T: EntryTuning>(
        &mut self,
        case: &T,
        offered: Rc<seismic::OnDevice>,
        statics: &NativeSpecialization,
        key: TuningKey,
        shapes: &[PointShape],
        defaults: &NativeSpecialization,
        reference: &NativeSpecialization,
    ) -> Result<Option<NativeSpecialization>, CatalogFailure> {
        let failure = |outcome: String| CatalogFailure::Tuning {
            entry: key.0,
            bindings: key.1.clone(),
            outcome,
        };
        let Phase::Count { launches, .. } = &mut self.phase else {
            unreachable!("the phase is the count");
        };
        if let Some(count) = launches.get_mut(&key) {
            *count += case.launches();
            return Ok(None);
        }
        launches.insert(key.clone(), case.launches());
        // An earlier round of this search decided the unit.
        if self.chosen.contains_key(&key) {
            return Ok(None);
        }
        // A pinned unit's choice is final here, as a stored one is: it is
        // the unit's choice from the count on, so whatever depends on the
        // unit (a composed recipe's qualification) finds it in every phase.
        if let pinned::Pinned::Chosen(chosen, choice) =
            pinned::lookup(&key, &offered).map_err(failure)?
        {
            self.context.observer.event(&TuningEvent::Pinned {
                entry: key.0,
                bindings: key.1.clone(),
                statics: key.2.statics.clone(),
                choice,
                configuration: Configuration::of(&chosen),
            });
            self.chosen.insert(key, chosen);
            return Ok(None);
        }
        // A valid cached final choice is never searched again. The first
        // preparation alone owns the fixed tuning allowance.
        let began = Instant::now();
        let cached = self
            .stored(case, statics, shapes, defaults, reference)
            .map_err(failure)?;
        let slot = cached.as_ref().map(|(_, slot, _)| slot.clone());
        let settled = if let Some((_, _, Some((choice, receipt)))) = cached {
            // A later load is metadata only: the walk that prepares the
            // choice forms what it serves, once.
            let tuned = tuned_entry(
                key.0,
                key.1.clone(),
                choice,
                receipt,
                TuningOrigin::Stored,
                TuningTime::default(),
                began,
            );
            self.finish(key.clone(), tuned);
            true
        } else {
            // Counting opens searches without formation. The mandatory
            // phase forms every canonical artifact together; a surveyed unit
            // is opened by its survey after the search.
            if survey_plan(key.0).is_none() {
                let requirement = self.context.numerical_profile.requirement(&case.entry());
                let search = case
                    .open(self.charges, statics, requirement)
                    .map_err(|error| failure(error.to_string()))?;
                let cases: UnitCases<T::Case> = UnitCases {
                    points: shapes.iter().map(|_| None).collect(),
                    guard: None,
                };
                let logical_statics = case
                    .statics(&self.model())
                    .map(|entries| {
                        entries
                            .into_iter()
                            .map(|(name, value)| (name.to_owned(), value))
                            .collect::<BTreeMap<_, _>>()
                    })
                    .map_err(failure)?;
                self.prepared.insert(
                    key.clone(),
                    Box::new(PreparedUnit {
                        case: case.clone(),
                        implementation: offered,
                        logical_statics,
                        shapes: shapes.to_vec(),
                        defaults: defaults.clone(),
                        reference: reference.clone(),
                        search,
                        cases,
                        mandatory: Duration::ZERO,
                    }),
                );
            }
            if let Some(slot) = slot {
                self.slots.insert(key.clone(), slot);
            }
            let Phase::Count { canonical, .. } = &mut self.phase else {
                unreachable!("the phase is the count");
            };
            canonical.insert(key.clone(), defaults.clone());
            false
        };
        // A surveyed unit is surveyed by the walk after the search.
        if !settled && survey_plan(key.0).is_none() {
            let Phase::Count { searching, .. } = &mut self.phase else {
                unreachable!("the phase is the count");
            };
            searching.push(key);
        }
        Ok(None)
    }

    /// Measure one searching unit's defaults at the points every candidate
    /// must pass, within the tuning time left, keeping the inputs built for
    /// its search.
    fn census_unit<T: EntryTuning>(
        &mut self,
        case: &T,
        offered: Rc<seismic::OnDevice>,
        statics: &NativeSpecialization,
        key: TuningKey,
        shapes: Vec<PointShape>,
    ) -> Result<Option<NativeSpecialization>, CatalogFailure> {
        let failure = |outcome: String| CatalogFailure::Tuning {
            entry: key.0,
            bindings: key.1.clone(),
            outcome,
        };
        let Phase::Census { launches, units, .. } = &self.phase else {
            unreachable!("the phase is the census");
        };
        if !launches.contains_key(&key) {
            return Ok(None);
        }
        if units.iter().any(|unit| *unit.key() == key) {
            return Ok(None);
        }
        let prepared = self
            .prepared
            .remove(&key)
            .ok_or_else(|| failure("canonical preparation missing".into()))?;
        let PreparedUnit {
            logical_statics,
            defaults,
            reference,
            search,
            cases,
            mandatory,
            ..
        } = *prepared
            .into_any()
            .downcast::<PreparedUnit<T>>()
            .map_err(|_| failure("canonical preparation case mismatch".into()))?;
        let mut unit = CaseUnit {
            case: case.clone(),
            key: key.clone(),
            implementation: offered,
            statics: statics.clone(),
            defaults,
            reference,
            logical_statics,
            shapes,
            cases,
            search,
            share: 0.,
            spent: mandatory,
            stages: 0,
            resident_footprint: None,
            formed: None,
            forming_quote: Cell::new(None),
            publishing: self.publishing.clone(),
            unpublished: true,
            settled: None,
            marker: std::marker::PhantomData,
        };
        if unit.shapes.iter().all(|shape| shape.weight == 0.) {
            // A unit without serving demand has no optional work: nothing
            // could be ranked. Its canonical default is its record, settled
            // now and stating it was made without demand
            // ([`StoredChoice::demanded`]): a later load without demand
            // reads it, and one that serves the unit searches it.
            unit.settle(self)?;
            unit.finish(self)?;
            let Phase::Census { launches, .. } = &mut self.phase else {
                unreachable!("the phase is the census");
            };
            launches.remove(&key);
            return Ok(None);
        }
        let Phase::Census { units, .. } = &mut self.phase else {
            unreachable!("the phase is the census");
        };
        units.push(Box::new(unit));
        Ok(None)
    }

    /// A load met a unit without a stored record: stop and report it, or
    /// count it as served at its canonical default, as the load's host
    /// asked. Nothing is published for it: only a search publishes, so a
    /// later search still finds the unit unsearched.
    fn unprepared_unit(
        &mut self,
        entry: &'static str,
        bindings: String,
        statics: BTreeMap<String, u64>,
    ) -> Result<(), CatalogFailure> {
        match self.phase {
            Phase::Serve(UnpreparedUnits::Report) => {
                Err(CatalogFailure::Unprepared { entry, bindings })
            }
            Phase::Serve(UnpreparedUnits::ServeDefaults) => {
                self.unprepared += 1;
                self.context.observer.event(&TuningEvent::Unprepared {
                    entry,
                    bindings,
                    statics,
                });
                Ok(())
            }
            Phase::Count { .. } | Phase::Census { .. } | Phase::Searched => {
                unreachable!("only a load meets a unit without a record")
            }
        }
    }

    /// A unit's choice once the search is over: the one its record was
    /// published with, read without preparing anything. A unit a
    /// development survey owns (feature `tuning-survey`) took no part in
    /// the search and is surveyed here, in the search's process.
    fn searched_unit<T: EntryTuning>(
        &mut self,
        case: &T,
        statics: &NativeSpecialization,
        key: TuningKey,
        shapes: Vec<PointShape>,
        defaults: &NativeSpecialization,
        reference: &NativeSpecialization,
    ) -> Result<Option<NativeSpecialization>, CatalogFailure> {
        if let Some(chosen) = self.chosen.get(&key) {
            return Ok(Some(chosen.clone()));
        }
        #[cfg(feature = "tuning-survey")]
        if let Some(plan) = survey::plan(key.0) {
            let (entry, bindings) = (key.0, key.1.clone());
            let failure = |outcome: String| CatalogFailure::Tuning {
                entry,
                bindings: bindings.clone(),
                outcome,
            };
            let offered = self.offered_for(case).map_err(failure)?;
            let began = Instant::now();
            self.context.observer.event(&TuningEvent::Started {
                entry,
                bindings: bindings.clone(),
                points: shapes.len(),
            });
            let result = self
                .survey(case, entry, &bindings, statics, &shapes, plan)
                .map_err(failure)?;
            // A surveyed unit takes no part in the division of the tuning
            // time: the most a search of it could be given is all of it.
            survey::record(&key, self.budget(), &result).map_err(failure)?;
            let result = self
                .publish(
                    &key,
                    true,
                    |_device, choice| {
                        validate_choice_with_offered::<T>(&offered, choice, &shapes, defaults, reference)
                    },
                    || Ok(result),
                )
                .map_err(|error| unit_failure(&key, error))?;
            let tuned = searched_entry(entry, bindings, result, self.budget(), began);
            return Ok(Some(self.finish(key, tuned)));
        }
        #[cfg(feature = "tuning-survey")]
        if survey::installed() && self.stale() {
            // An earlier surveyed prerequisite replaced its default; the next
            // round counts and searches this dependant at the replacement.
            return Ok(None);
        }
        #[cfg(not(feature = "tuning-survey"))]
        let _ = (case, statics, shapes, defaults, reference);
        Err(unit_failure(
            &key,
            "the search published no choice for this unit",
        ))
    }

    /// The choice a load prepares one unit with: a pinned choice, its
    /// stored record's, or, for a unit without a record, its canonical
    /// default (`defaults`) when the load serves defaults
    /// ([`Self::unprepared_unit`]).
    fn served_unit<T: EntryTuning>(
        &mut self,
        case: &T,
        offered: &seismic::OnDevice,
        statics: &NativeSpecialization,
        key: TuningKey,
        shapes: Vec<PointShape>,
        defaults: &NativeSpecialization,
        reference: &NativeSpecialization,
    ) -> Result<NativeSpecialization, CatalogFailure> {
        let entry = key.0;
        let bindings = key.1.clone();
        let failure = |outcome: String| CatalogFailure::Tuning {
            entry,
            bindings: bindings.clone(),
            outcome,
        };
        if let Some(chosen) = self.chosen.get(&key) {
            return Ok(chosen.clone());
        }
        if let pinned::Pinned::Chosen(chosen, choice) =
            pinned::lookup(&key, offered).map_err(failure)?
        {
            self.context.observer.event(&TuningEvent::Pinned {
                entry,
                bindings: bindings.clone(),
                statics: key.2.statics.clone(),
                choice,
                configuration: Configuration::of(&chosen),
            });
            self.chosen.insert(key, chosen.clone());
            return Ok(chosen);
        }
        let began = Instant::now();
        let stored = self
            .stored(case, statics, &shapes, defaults, reference)
            .map_err(failure)?;
        let Some((_, _, Some((choice, receipt)))) = stored else {
            self.unprepared_unit(entry, bindings, key.2.statics.clone())?;
            self.chosen.insert(key, defaults.clone());
            return Ok(defaults.clone());
        };
        let tuned = tuned_entry(
            entry,
            bindings,
            choice,
            receipt,
            TuningOrigin::Stored,
            TuningTime::default(),
            began,
        );
        Ok(self.finish(key, tuned))
    }

    /// The digest of the native implementation `case` is tuned on at
    /// `statics`, computed once for each implementation. Computing it
    /// renders the implementation's source, and units that differ only in
    /// what they are measured at share one implementation: an attention
    /// decode unit per span class rendered the same source once each, 5 ms
    /// a time (GB10 and M4 Pro, 2026-10-10).
    fn implementation_digest<T: EntryTuning>(
        &self,
        case: &T,
        statics: &NativeSpecialization,
    ) -> Result<String, String> {
        let key = (
            <T::Entry as seismic::Entry>::NAME,
            case.entry().elements().to_vec(),
            statics.clone(),
        );
        if let Some(digest) = self.digests.borrow().get(&key) {
            return Ok(digest.clone());
        }
        let digest = case
            .digest(&self.charges.device(), statics)
            .map_err(|error| error.to_string())?;
        self.digests.borrow_mut().insert(key, digest.clone());
        Ok(digest)
    }

    /// The cache slot of the unit `case` is at `statics` and the valid result
    /// it holds; none without a cache or when a survey replaces the unit's
    /// search.
    fn stored<T: EntryTuning>(
        &self,
        case: &T,
        statics: &NativeSpecialization,
        shapes: &[PointShape],
        defaults: &NativeSpecialization,
        reference: &NativeSpecialization,
    ) -> Result<Option<StoredSlot<'a>>, String> {
        let entry = <T::Entry as seismic::Entry>::NAME;
        let Some(cache) = self.context.cache.filter(|_| survey_plan(entry).is_none()) else {
            return Ok(None);
        };
        let digest = self.implementation_digest(case, statics)?;
        let requirement = self.context.numerical_profile.requirement(&case.entry());
        let key = TuningCacheKey::of(&tuning_key_material(
            &self.charges.device(),
            entry,
            &case.bindings(),
            statics,
            &digest,
            requirement.activation(),
            shapes,
        ));
        // A provisional record is what a search abandoned before its optional
        // work stopped left: the unit has no choice yet, and is searched
        // again as if nothing were stored. A record made without demand is
        // the unit's choice only for a load without demand for it: one that
        // serves the unit searches it. The store's key holds no demand.
        let demanded = shapes.iter().any(|shape| shape.weight > 0.);
        let budget = self.budget();
        let needs_receipts = self.context.observer.needs_receipts();
        let usable = |choice: &StoredChoice| {
            choice.settled && (choice.demanded || !demanded) && choice.searched_within(budget)
        };
        // A fresh preparation searches again and replaces the stored record.
        // Any other serves the stored record under this load's requirement.
        // Under the requirement it was searched under, that is its stored
        // choice, and its evidence stays unread on disk unless the observer
        // needs receipts. Its measurements are the same facts under every α,
        // so under another the evidence is read and chosen from again, with
        // nothing formed or measured. The store keeps a choice and its
        // evidence together, so requested evidence that cannot be read is a
        // broken store, not a miss.
        let stored = match self.context.settings.fresh {
            true => None,
            false => cache.tuning::<StoredChoice>(&key, |choice| {
                usable(choice) && (choice.requirement != requirement || needs_receipts)
            })?,
        };
        let hit = match stored.filter(|(choice, _)| usable(choice)) {
            None => None,
            Some((choice, evidence)) if choice.requirement == requirement => {
                let receipt = match evidence {
                    Some(evidence) => Receipt::Stored(evidence),
                    None => Receipt::Unread,
                };
                Some((choice, receipt))
            }
            Some((stored, evidence)) => {
                let evidence = evidence.expect("evidence read whenever requirement differs");
                let mut result = evidence.read()?;
                seismic::reselect(&mut result, &requirement);
                // What stopped the record's search is the stored choice's
                // to say: the evidence knows only whether it was complete.
                let choice = StoredChoice {
                    stop: stored.stop,
                    settled: stored.settled,
                    ..StoredChoice::of(&result, Duration::from_millis(stored.budget_ms))
                };
                Some((choice, Receipt::Held(Arc::new(result))))
            }
        };
        if let Some((choice, _)) = &hit {
            // Reading a stored choice is metadata only. Its key binds the
            // implementation, the device and the served shapes it was
            // formed and checked for; the walk that prepares it forms what
            // it serves, once.
            let offered = self.offered_for(case)?;
            validate_choice_with_offered::<T>(&offered, choice, shapes, defaults, reference)?;
        }
        Ok(Some((cache, key, hit)))
    }

    /// Survey `case` at `statics` at `shapes`: every admissible
    /// configuration measured at every point.
    #[cfg(feature = "tuning-survey")]
    fn survey<T: EntryTuning>(
        &mut self,
        case: &T,
        entry: &'static str,
        bindings: &str,
        statics: &NativeSpecialization,
        shapes: &[PointShape],
        plan: seismic::SurveyPlan,
    ) -> Result<TuningResult, String> {
        let requirement = self.context.numerical_profile.requirement(&case.entry());
        let mut cases = UnitCases {
            points: shapes.iter().map(|_| None).collect(),
            guard: None,
        };
        let charges = self.charges;
        let observer = self.context.observer;
        let result = case
            .tune(
                charges,
                statics,
                &mut SurveyedPoints {
                    points: UnitPoints {
                        case,
                        shapes,
                        inputs: self.inputs(),
                        cases: &mut cases,
                    },
                    observer,
                    entry,
                    bindings,
                },
                requirement,
                Strategy::Survey(plan),
            )
            .map_err(|error| error.to_string());
        // The survey's cases are gone: nothing binds what it imported.
        drop(cases);
        self.inputs().release_unheld();
        result
    }

    /// Record a unit's outcome and report it.
    fn finish(&mut self, key: TuningKey, mut tuned: TunedEntry) -> NativeSpecialization {
        tuned.statics = key.2.statics.clone();
        self.context
            .observer
            .event(&TuningEvent::Finished(tuned.clone()));
        let chosen = tuned.overall.specialization();
        pinned::record(&key, &chosen);
        self.tuned.push(tuned);
        self.chosen.insert(key, chosen.clone());
        chosen
    }

    /// What the static values of this tuning's cases derive from.
    pub fn model(&self) -> ModelInputs<'a> {
        ModelInputs {
            definition: self.context.definition,
            limits: self.limits,
            load: self.weights.load(),
        }
    }
}

/// A surveyed unit's points, which report the survey's progress to the
/// tuning's observer ([`TuningEvent::Surveyed`]).
#[cfg(feature = "tuning-survey")]
struct SurveyedPoints<'s, P> {
    points: P,
    observer: &'s dyn TuningObserver,
    entry: &'static str,
    bindings: &'s str,
}

#[cfg(feature = "tuning-survey")]
impl<E: seismic::Entry, P: seismic::PointSource<'static, E>> seismic::PointSource<'static, E>
    for SurveyedPoints<'_, P>
{
    fn release(&mut self, point: usize) {
        self.points.release(point);
    }

    fn points(&self) -> Vec<seismic::PointSpec> {
        self.points.points()
    }

    fn served(&self) -> Vec<BTreeMap<String, u64>> {
        self.points.served()
    }

    fn build(&mut self, point: usize) -> Result<seismic::PointInputs<'static>, BuildError> {
        self.points.build(point)
    }

    fn surveyed(&mut self, progress: seismic::SurveyProgress) {
        self.observer.event(&TuningEvent::Surveyed {
            entry: self.entry,
            bindings: self.bindings.to_owned(),
            progress,
        });
    }
}

/// Canonical formation uses only served geometry. Input construction and
/// observations are unavailable during prerequisites and cache verification.
struct CanonicalPoints<'a, T> {
    case: &'a T,
    shapes: &'a [PointShape],
}
impl<T: EntryTuning> seismic::PointSource<'static, T::Entry> for CanonicalPoints<'_, T> {
    fn points(&self) -> Vec<seismic::PointSpec> {
        point_specs(self.shapes)
    }
    fn served(&self) -> Vec<BTreeMap<String, u64>> {
        self.case.served_dimensions(self.shapes)
    }
    fn build(&mut self, _: usize) -> Result<seismic::PointInputs<'static>, BuildError> {
        Err("canonical formation cannot construct numerical observations".into())
    }
}
fn point_specs(shapes: &[PointShape]) -> Vec<seismic::PointSpec> {
    shapes
        .iter()
        .zip(census_points(shapes))
        .map(|(shape, census)| seismic::PointSpec {
            label: shape.label.clone(),
            weight: shape.weight,
            class: shape.class.clone(),
            cost: shape.cost(),
            census,
        })
        .collect()
}

/// One unit's points, whose inputs are built when Seismic admits them, once
/// for the unit's census and search.
struct UnitPoints<'u, 'w, 'a, T: EntryTuning> {
    case: &'u T,
    shapes: &'u [PointShape],
    inputs: TuningInputs<'w, 'a>,
    cases: &'u mut UnitCases<T::Case>,
}

impl<T: EntryTuning> seismic::PointSource<'static, T::Entry> for UnitPoints<'_, '_, '_, T> {
    fn release(&mut self, point: usize) {
        self.cases.points[point] = None;
        self.inputs.release_unheld();
    }

    fn points(&self) -> Vec<seismic::PointSpec> {
        point_specs(self.shapes)
    }

    fn served(&self) -> Vec<BTreeMap<String, u64>> {
        self.case.served_dimensions(self.shapes)
    }

    fn build(&mut self, point: usize) -> Result<seismic::PointInputs<'static>, BuildError> {
        if self.cases.points[point].is_none() {
            let built = self.case.rotation(&mut self.inputs, &self.shapes[point])?;
            if self.cases.guard.is_none()
                && built.first().is_some_and(|case| {
                    T::state(case)
                        .iter()
                        .any(|(_, state)| state.backing.byte_len() > 0)
                })
            {
                self.cases.guard = Some(point);
            }
            self.cases.points[point] = Some(built);
        }
        let guard = self.cases.guard == Some(point);
        let cases = self.cases.points[point]
            .as_mut()
            .expect("the point's cases were built above");
        let initialize = initializer(
            cases
                .iter()
                .flat_map(T::state)
                .map(|(_, state)| state)
                .collect(),
            guard,
        )?;
        // Every argument set of a point writes the same rows. The guard
        // observes its states' other rows too: a candidate may leave no
        // mark there, whatever error its written rows are allowed.
        let written = cases
            .iter()
            .take(1)
            .flat_map(T::state)
            .map(|(name, state)| {
                (
                    name.to_owned(),
                    seismic::WrittenRows {
                        rows: state.written.clone(),
                        observe_rest: guard,
                    },
                )
            })
            .collect();
        let workload = self.case.workload(cases.len());
        Ok(seismic::point_inputs::<T::Entry>(
            cases.iter_mut().map(T::args).collect(),
            workload,
            initialize,
            written,
        ))
    }
}

/// The survey plan replacing `entry`'s search, when a development survey
/// names it (feature `tuning-survey`).
#[cfg(feature = "tuning-survey")]
fn survey_plan(entry: &str) -> Option<seismic::SurveyPlan> {
    survey::plan(entry)
}

#[cfg(not(feature = "tuning-survey"))]
fn survey_plan(_entry: &str) -> Option<seismic::SurveyPlan> {
    None
}

/// What a stored tuning result is valid for (§C2), rendered canonically: the
/// tuning version, the device with its toolchain and driver, the
/// unit, the implementation's digest, the definition of its measurements
/// against the default (the comparison's version and the activation type
/// subjects are measured against, `activation`), and the shapes it was
/// measured at. The budget bounds how far the search could reach, so the
/// record states the one it was searched within and serves any load whose
/// budget is no larger ([`StoredChoice::searched_within`]), not part of the
/// key. How it was
/// otherwise searched (settings, workload weights, the points timed) is not:
/// a better search never invalidates a result that is still correct; see
/// [`SEARCH_VERSION`]. Neither is the caller's α: it judges the stored
/// measurements and changes none, so a load under another α reads the same
/// record and chooses from it again ([`seismic::reselect`]).
fn tuning_key_material(
    device: &Device,
    entry: &str,
    bindings: &str,
    statics: &NativeSpecialization,
    digest: &str,
    activation: Option<DType>,
    shapes: &[PointShape],
) -> String {
    let mut shapes = shapes
        .iter()
        .map(|shape| shape.label.as_str())
        .collect::<Vec<_>>();
    shapes.sort_unstable();
    format!(
        "tuning {SEARCH_VERSION}\ndevice {}\nentry {entry}\nbindings {bindings}\n\
         statics {}\nimplementation {digest}\ncomparison {} steps {activation:?}\nshapes {}",
        device.tuning_identity(),
        FixedValues::of(statics).key_text(),
        seismic::COMPARISON_VERSION,
        shapes.join(","),
    )
}

/// The outcome of a unit whose search just produced `result`.
fn searched_entry(
    entry: &'static str,
    bindings: String,
    result: TuningResult,
    budget: Duration,
    began: Instant,
) -> TunedEntry {
    let choice = StoredChoice::of(&result, budget);
    let time = result.time.clone();
    tuned_entry(
        entry,
        bindings,
        choice,
        Receipt::Held(Arc::new(result)),
        TuningOrigin::Searched,
        time,
        began,
    )
}

/// The outcome of a unit that serves `choice`, whose evidence is `receipt`.
fn tuned_entry(
    entry: &'static str,
    bindings: String,
    choice: StoredChoice,
    receipt: Receipt,
    origin: TuningOrigin,
    time: TuningTime,
    began: Instant,
) -> TunedEntry {
    TunedEntry {
        entry,
        bindings,
        overall: choice.overall,
        statics: BTreeMap::new(),
        origin,
        qualified: matches!(
            choice.disposition,
            seismic::TuningDisposition::QualifiedCandidate
        ),
        stop: choice.stop,
        coverage: choice.coverage,
        progress: None,
        measured: choice.measured,
        excluded: choice.excluded,
        rejections: choice.rejections,
        first_rejection: choice.first_rejection,
        seconds: began.elapsed().as_secs_f64(),
        time,
        receipt,
    }
}

/// Host RAM the OS can give a taker now ([`seismic::Supply::total`] of a
/// [`seismic::host_sample`]): a compile burst's price is how far it falls.
pub(super) fn host_room() -> u64 {
    seismic::host_sample().supply.total()
}

/// What one thread of a wave of `threads` compiles held: how far the host's
/// room fell from `before`, its reading as the wave began, to `lowest`, its
/// least as any of the wave's compiles ended, for each thread. The fall
/// counts the compiles' memory in any process, a toolchain's compiler
/// service as well as this one, which the process's footprint does not.
/// None where no compile ended (`lowest` is missing) or the room did not
/// fall.
pub(super) fn compile_wave_price(before: u64, lowest: Option<u64>, threads: usize) -> Option<u64> {
    let fell = before.checked_sub(lowest?).filter(|fell| *fell > 0)?;
    Some(fell / threads.max(1) as u64)
}

#[cfg(test)]
mod estimated_times_tests {
    use super::*;

    fn shape(rows: u64) -> PointShape {
        PointShape {
            label: format!("m{rows}"),
            weight: 1.0,
            terms: vec![(0, 1.0)],
            rows,
            sequences: 1,
            context: None,
            class: None,
        }
    }

    #[test]
    fn physics_estimator_ranks_heavy_prefill_and_decode_ahead_of_tiny_n32() {
        let nvfp4 = Element::named("nvfp4g16").unwrap();
        let bf16 = Element::bf16();
        let routed_experts = estimated_point_seconds(
            &UnitWork::Routed {
                work: RoutedWork {
                    experts: 128,
                    selected: 8,
                    projections: 3,
                    hidden: 2304,
                    features: 1152,
                },
                weights: vec![nvfp4, nvfp4, nvfp4],
            },
            &shape(2048),
        );
        let prefill_segments = estimated_point_seconds(
            &UnitWork::Segments {
                k: 2304,
                g: 1,
                segments: vec![(2304, nvfp4), (2304, nvfp4), (2304, nvfp4)],
            },
            &shape(2048),
        );
        let decode_routed = estimated_point_seconds(
            &UnitWork::Routed {
                work: RoutedWork {
                    experts: 128,
                    selected: 8,
                    projections: 2,
                    hidden: 2304,
                    features: 1152,
                },
                weights: vec![nvfp4, nvfp4],
            },
            &shape(2),
        );
        let decode_segments = estimated_point_seconds(
            &UnitWork::Segments {
                k: 2304,
                g: 1,
                segments: vec![(2304, nvfp4), (2304, nvfp4), (2304, nvfp4)],
            },
            &shape(1),
        );
        let tiny_n32 = estimated_point_seconds(
            &UnitWork::Dense {
                rows: 2304,
                cols: 32,
                groups: 1,
                weights: vec![bf16],
            },
            &shape(1),
        );
        assert!(
            routed_experts > prefill_segments
                && prefill_segments > decode_routed
                && decode_routed > decode_segments
                && decode_segments > tiny_n32 * 5.0,
            "unexpected ordering: routed_experts={routed_experts:.6}, prefill_segments={prefill_segments:.6}, decode_routed={decode_routed:.6}, decode_segments={decode_segments:.6}, tiny_n32={tiny_n32:.6}"
        );
    }

    #[test]
    fn routed_experts_top8_computes_typed_flops_distinct_bytes_and_roi_ranking() {
        let shape_cfg = routed::RoutedShape {
            hidden: 2304,
            experts: 128,
            selected: 8,
            features: 1152,
            shared: 0,
        };
        let nvfp4 = Element::named("nvfp4g16").unwrap();
        let bf16 = Element::bf16();
        let experts_tuning = routed::RoutedExpertsTuning {
            expert_gate: nvfp4,
            expert_up: nvfp4,
            expert_down: nvfp4,
            activation: bf16,
            shape: shape_cfg,
            scopes: Vec::new(),
            chunk_div: 1,
            input_basis: false,
        };
        let expand_tuning = routed::RoutedExpandTuning {
            expert_gate: nvfp4,
            expert_up: nvfp4,
            shared_gate: bf16,
            shared_up: bf16,
            activation: bf16,
            shape: shape_cfg,
            scopes: Vec::new(),
            experts: 128,
            expert_rht: 0,
            shared_rht: 0,
        };
        let output_tuning = routed::RoutedOutputTuning {
            expert_down: nvfp4,
            shared_down: bf16,
            norm: bf16,
            activation: bf16,
            shape: shape_cfg,
            scopes: Vec::new(),
            experts: 128,
            expert_rht: 0,
            shared_rht: 0,
        };
        let route_tuning = routed::RoutedRouteTuning {
            norm: bf16,
            router: bf16,
            activation: bf16,
            shape: shape_cfg,
            scopes: Vec::new(),
            epsilon: 1e-6,
            decode: true,
        };

        let work = experts_tuning
            .routed_work()
            .expect("RoutedExpertsTuning declares typed routed work");
        assert_eq!(
            work,
            RoutedWork {
                experts: 128,
                selected: 8,
                projections: 3,
                hidden: 2304,
                features: 1152,
            }
        );
        assert_eq!(expand_tuning.routed_work().unwrap().projections, 2);
        assert_eq!(output_tuning.routed_work().unwrap().projections, 1);
        assert_eq!(
            route_tuning.routed_work().unwrap(),
            RoutedWork {
                experts: 1,
                selected: 1,
                projections: 1,
                hidden: 2304,
                features: 128,
            }
        );

        let statics = BTreeMap::from([("H".into(), 2304), ("F".into(), 1152), ("T".into(), 64)]);
        let experts_unit_work = experts_tuning.unit_work(&statics);
        // nvfp4g16: 4-bit codes (0.5 B/elem) + 1 UE4M3 scale byte per 16 (0.0625 B/elem) = 0.5625 B/elem.
        let nvfp4_bpe = element_bytes_per_element(nvfp4);
        assert!((nvfp4_bpe - 36.0 / 64.0).abs() < 1e-12);
        for rows in [1_u64, 8, 64, 512, 2048] {
            let m = rows as f64;
            let point = shape(rows);
            let (bytes, flops) = estimated_point_work(&experts_unit_work, &point);
            let old_flops = 4.0 * m * 2304.0 * 1152.0;
            let expected_flops = 2.0 * 3.0 * m * 8.0 * 2304.0 * 1152.0;
            assert!((flops - expected_flops).abs() < 1.0);
            assert!((flops / old_flops - 12.0).abs() < 1e-9);

            let expected_active = (128.0 * (1.0 - (1.0 - 8.0 / 128.0_f64).powf(m)))
                .clamp(8.0, (8.0 * m).min(128.0));
            let expected_bytes = 3.0 * expected_active * 2304.0 * 1152.0 * nvfp4_bpe
                + m * 8.0 * (2304.0 + 1152.0) * 2.0;
            assert!(
                (bytes - expected_bytes).abs() < 1e-3,
                "M={rows}: bytes={bytes} vs expected={expected_bytes}"
            );
        }

        // Priority/ROI share ranking: prefill routed_experts (M=2048) must outrank
        // dense prefill project_segments (M=2048) and decode units.
        let routed_prefill = estimated_point_seconds(&experts_unit_work, &shape(2048));
        let dense_prefill = estimated_point_seconds(
            &UnitWork::Segments {
                k: 2304,
                g: 1,
                segments: vec![(2304, nvfp4), (2304, nvfp4), (2304, nvfp4)],
            },
            &shape(2048),
        );
        let decode_expand = estimated_point_seconds(
            &expand_tuning.unit_work(&BTreeMap::from([
                ("H".into(), 2304),
                ("F".into(), 1152),
                ("K".into(), 8),
            ])),
            &shape(1),
        );
        let decode_down = estimated_point_seconds(
            &output_tuning.unit_work(&BTreeMap::from([
                ("H".into(), 2304),
                ("F".into(), 1152),
                ("K".into(), 8),
            ])),
            &shape(1),
        );
        let ranked = shares(
            &[
                vec![routed_prefill],
                vec![dense_prefill],
                vec![decode_expand],
                vec![decode_down],
            ],
            &[1.0],
        );
        assert!(
            ranked[0] > ranked[1] && ranked[1] > ranked[2] && ranked[2] > ranked[3],
            "unexpected share ranking: routed_prefill={:.4}, dense_prefill={:.4}, decode_expand={:.4}, decode_down={:.4}",
            ranked[0],
            ranked[1],
            ranked[2],
            ranked[3]
        );
    }

    #[derive(Clone)]
    struct MisleadingStringsWrapper<T>(T);

    impl<T: EntryTuning> EntryTuning for MisleadingStringsWrapper<T> {
        type Entry = T::Entry;
        type Case = T::Case;

        fn bindings(&self) -> String {
            "W=f32,GW=f32,UW=f32,DW=f32,not_routed".into()
        }
        fn launches(&self) -> usize {
            self.0.launches()
        }
        fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
            self.0.statics(inputs)
        }
        fn routed_work(&self) -> Option<RoutedWork> {
            self.0.routed_work()
        }
        fn unit_work(&self, statics: &BTreeMap<String, u64>) -> UnitWork {
            self.0.unit_work(statics)
        }
        fn points(&self, limits: TuningLimits) -> Vec<PointShape> {
            self.0.points(limits)
        }
        fn rotation(
            &self,
            inputs: &mut TuningInputs<'_, '_>,
            point: &PointShape,
        ) -> Result<Vec<Self::Case>, BuildError> {
            self.0.rotation(inputs, point)
        }
        fn args<'a>(case: &'a mut Self::Case) -> <Self::Entry as seismic::Entry>::Args<'a> {
            T::args(case)
        }
        fn open(
            &self,
            charges: &seismic::Charges,
            statics: &NativeSpecialization,
            validation: seismic::NumericalRequirement,
        ) -> Result<Box<dyn EntrySearch<Self::Entry>>, TuneError> {
            self.0.open(charges, statics, validation)
        }
        fn digest(
            &self,
            device: &Device,
            statics: &NativeSpecialization,
        ) -> Result<String, TuneError> {
            self.0.digest(device, statics)
        }
        fn entry(&self) -> seismic::BoundEntry<Self::Entry> {
            self.0.entry()
        }
        #[cfg(feature = "tuning-survey")]
        fn tune(
            &self,
            charges: &seismic::Charges,
            statics: &NativeSpecialization,
            points: &mut dyn seismic::PointSource<'_, Self::Entry>,
            validation: seismic::NumericalRequirement,
            strategy: Strategy,
        ) -> Result<TuningResult, TuneError> {
            self.0
                .tune(charges, statics, points, validation, strategy)
        }
    }

    #[test]
    fn work_estimator_ignores_entry_and_bindings_strings_and_uses_packed_element_geometry() {
        let nvfp4 = Element::named("nvfp4g16").unwrap();
        let mxfp8 = Element::named("mxfp8g32").unwrap();
        let q4_0 = Element::named("gguf_q4_0").unwrap();
        let bf16 = Element::bf16();

        assert!((element_bytes_per_element(bf16) - 2.0).abs() < 1e-12);
        assert!((element_bytes_per_element(q4_0) - 18.0 / 32.0).abs() < 1e-12);
        assert!((element_bytes_per_element(nvfp4) - 36.0 / 64.0).abs() < 1e-12);
        assert!((element_bytes_per_element(mxfp8) - 33.0 / 32.0).abs() < 1e-12);

        let shape_cfg = routed::RoutedShape {
            hidden: 2304,
            experts: 128,
            selected: 8,
            features: 1152,
            shared: 0,
        };
        let make_experts = |el: Element| routed::RoutedExpertsTuning {
            expert_gate: el,
            expert_up: el,
            expert_down: el,
            activation: bf16,
            shape: shape_cfg,
            scopes: Vec::new(),
            chunk_div: 1,
            input_basis: false,
        };

        let statics = BTreeMap::from([("H".into(), 2304), ("F".into(), 1152)]);
        let point = shape(2048);

        // 1. Changing bindings string / entry name wrapper with identical typed workload
        //    must produce the exact same work estimate.
        let base = make_experts(nvfp4);
        let wrapped = MisleadingStringsWrapper(base.clone());
        assert_ne!(base.bindings(), wrapped.bindings());
        assert_eq!(base.unit_work(&statics), wrapped.unit_work(&statics));
        assert_eq!(
            estimated_point_work(&base.unit_work(&statics), &point),
            estimated_point_work(&wrapped.unit_work(&statics), &point)
        );
        assert_eq!(
            estimated_point_seconds(&base.unit_work(&statics), &point),
            estimated_point_seconds(&wrapped.unit_work(&statics), &point)
        );

        // Dense expand / up / output also declare typed projections without entry-name checks.
        let dense_expand = cases::DenseExpandTuning {
            hidden: 2304,
            features: 1152,
            norm: bf16,
            gate: nvfp4,
            up: nvfp4,
            activation: bf16,
            gate_kind: magnitude_family_contracts::WeightKind::DenseGate,
            up_kind: magnitude_family_contracts::WeightKind::DenseUp,
            limit: None,
            function: 0,
            scopes: Vec::new(),
            epsilon: 1e-6,
            pre_normed: false,
            rht: 0,
        };
        let dense_up = cases::DenseUpTuning {
            hidden: 2304,
            features: 1152,
            norm: bf16,
            up: nvfp4,
            activation: bf16,
            up_kind: magnitude_family_contracts::WeightKind::DenseUp,
            function: 0,
            scopes: Vec::new(),
            epsilon: 1e-6,
        };
        let (expand_bytes, expand_flops) =
            estimated_point_work(&dense_expand.unit_work(&statics), &point);
        let (up_bytes, up_flops) = estimated_point_work(&dense_up.unit_work(&statics), &point);
        assert!((expand_flops - 2.0 * up_flops).abs() < 1.0);
        assert!(expand_bytes > up_bytes);

        // 2. Changing ONLY the bound Element representation changes bytes per actual
        //    packed block geometry (including scale planes) while keeping FLOPs identical.
        let (bytes_nvfp4, flops_nvfp4) =
            estimated_point_work(&make_experts(nvfp4).unit_work(&statics), &point);
        let (bytes_mxfp8, flops_mxfp8) =
            estimated_point_work(&make_experts(mxfp8).unit_work(&statics), &point);
        let (bytes_bf16, flops_bf16) =
            estimated_point_work(&make_experts(bf16).unit_work(&statics), &point);
        assert_eq!(flops_nvfp4, flops_mxfp8);
        assert_eq!(flops_mxfp8, flops_bf16);

        let act_bytes = 2048.0 * 8.0 * (2304.0 + 1152.0) * 2.0;
        let elems = 3.0 * 128.0 * 2304.0 * 1152.0;
        assert!((bytes_nvfp4 - (elems * (36.0 / 64.0) + act_bytes)).abs() < 1e-3);
        assert!((bytes_mxfp8 - (elems * (33.0 / 32.0) + act_bytes)).abs() < 1e-3);
        assert!((bytes_bf16 - (elems * 2.0 + act_bytes)).abs() < 1e-3);
        assert!(bytes_bf16 > bytes_mxfp8 && bytes_mxfp8 > bytes_nvfp4);
    }

    #[test]
    fn attention_rel_bias_and_output_declare_typed_work_invariant_to_role_names() {
        let nvfp4 = Element::named("nvfp4g16").unwrap();
        let bf16 = Element::bf16();

        // 1. AttentionRelBiasTuning with 8x3 heads (even with empty statics) prices
        //    all 24 query heads, not KV=1/G=1 (24x too low).
        let rel_bias_8x3 = attention::AttentionRelBiasTuning {
            activation: bf16,
            scopes: Vec::new(),
            window: None,
            kv_heads: 8,
            group: 3,
            head_dim: 128,
        };
        let rel_bias_1x1 = attention::AttentionRelBiasTuning {
            kv_heads: 1,
            group: 1,
            ..rel_bias_8x3.clone()
        };
        let empty_statics = BTreeMap::new();
        let rel_point = PointShape {
            label: "m512_c1024".into(),
            weight: 1.0,
            terms: vec![(0, 1.0)],
            rows: 512,
            sequences: 1,
            context: Some(1024),
            class: None,
        };
        let (bytes_8x3, flops_8x3) =
            estimated_point_work(&rel_bias_8x3.unit_work(&empty_statics), &rel_point);
        let (bytes_1x1, flops_1x1) =
            estimated_point_work(&rel_bias_1x1.unit_work(&empty_statics), &rel_point);
        let eff_ctx = 1024.0 + 0.5 * 512.0;
        let expected_kv_8x3 = 8.0 * eff_ctx * 128.0 * 4.0;
        let expected_q_8x3 = 512.0 * 24.0 * 128.0 * 2.0;
        let expected_flops_8x3 = 4.0 * 512.0 * 24.0 * eff_ctx * 128.0;
        assert!((bytes_8x3 - (expected_kv_8x3 + expected_q_8x3)).abs() < 1e-3);
        assert!((flops_8x3 - expected_flops_8x3).abs() < 1.0);
        assert!((flops_8x3 / flops_1x1 - 24.0).abs() < 1e-9);
        assert!(bytes_8x3 > bytes_1x1 * 8.0);

        // 2. AttentionOutputTuning with D=4096, Q=32, W=128, M=1 prices 16,777,216 weights
        //    and 33,554,432 contraction FLOPs (never Elementwise).
        let attn_shape = crate::AttentionShape {
            form: crate::planning::AttentionForm {
                gate: crate::planning::GateSpec::None,
                key_value: crate::planning::KeyValueSpec::Fresh {
                    key: (),
                    value: crate::planning::ValueSpec::Projected(()),
                },
                query_norm: true,
                key_norm: true,
                value_norm: false,
                sinks: false,
                rotary_adjacent: false,
                rotary_trailing: false,
                output_rotary: false,
                absorbed: None,
            },
            widths: crate::planning::AttentionWidths {
                hidden: 4096,
                kv_heads: 8,
                group: 4,
                rotary_pairs: 64,
                width: 128,
                picks: 0,
            },
            key_rounding: crate::planning::RoundingArgs::NONE,
        };
        let attn_output = attention::AttentionOutputTuning {
            output: nvfp4,
            activation: bf16,
            shape: attn_shape,
            input: (32, 128),
            scopes: Vec::new(),
            rht: 0,
        };
        let out_statics = BTreeMap::from([
            ("D".into(), 4096),
            ("Q".into(), 32),
            ("W".into(), 128),
            ("OS".into(), 0),
            ("OB".into(), 0),
            ("SN".into(), 1),
            ("IN".into(), 0),
        ]);
        let work = attn_output.unit_work(&out_statics);
        assert_eq!(
            work,
            UnitWork::Dense {
                rows: 4096,
                cols: 4096,
                groups: 1,
                weights: vec![nvfp4],
            }
        );
        let (out_bytes, out_flops) = estimated_point_work(&work, &shape(1));
        assert!((out_flops - 33_554_432.0).abs() < 1e-6);
        let expected_out_bytes = 16_777_216.0 * (36.0 / 64.0) + 1.0 * (4096.0 + 4096.0) * 2.0;
        assert!((out_bytes - expected_out_bytes).abs() < 1e-3);

        // 3. Binding-role / string rename invariance for AttentionOutputTuning and
        //    AttentionRelBiasTuning (confirming no dependence on W / NW / OW role strings).
        let wrapped_output = MisleadingStringsWrapper(attn_output.clone());
        let wrapped_rel_bias = MisleadingStringsWrapper(rel_bias_8x3.clone());
        assert_ne!(attn_output.bindings(), wrapped_output.bindings());
        assert_ne!(rel_bias_8x3.bindings(), wrapped_rel_bias.bindings());
        assert_eq!(
            estimated_point_work(&attn_output.unit_work(&out_statics), &shape(1)),
            estimated_point_work(&wrapped_output.unit_work(&out_statics), &shape(1))
        );
        assert_eq!(
            estimated_point_work(&rel_bias_8x3.unit_work(&empty_statics), &rel_point),
            estimated_point_work(&wrapped_rel_bias.unit_work(&empty_statics), &rel_point)
        );
    }

    #[test]
    fn cpu_dense_expand_uses_logical_geometry_when_backend_statics_omit_hidden_and_features() {
        let bf16 = Element::bf16();
        let expand = cases::DenseExpandTuning {
            hidden: 4096,
            features: 14336,
            norm: bf16,
            gate: bf16,
            up: bf16,
            activation: bf16,
            gate_kind: magnitude_family_contracts::WeightKind::DenseGate,
            up_kind: magnitude_family_contracts::WeightKind::DenseUp,
            limit: None,
            function: 0,
            scopes: Vec::new(),
            epsilon: 1e-6,
            pre_normed: false,
            rht: 0,
        };
        // Simulate CPU specialization statics (`GS`, `US` only — no `H` or `F`).
        let cpu_statics = BTreeMap::from([("GS".into(), 0), ("US".into(), 0)]);
        let work = expand.unit_work(&cpu_statics);
        let (_, flops) = estimated_point_work(&work, &shape(1));
        assert_eq!(flops, 234_881_024.0);
    }

    #[test]
    fn prepared_projection_shortlist_prices_shortlist_columns_instead_of_full_vocab() {
        let bf16 = Element::bf16();
        let statics = BTreeMap::from([("V".into(), 131_072), ("D".into(), 4096), ("S".into(), 64)]);
        let full = readout::PreparedProjectionTuning {
            scope: WeightScope::Target,
            kind: WeightKind::Output,
            weight: bf16,
            activation: bf16,
            rows: Some(131_072),
            columns: None,
            indexed: false,
            softcap: 0.0,
            rht: 0,
            coarse: 0,
        };
        let shortlist = readout::PreparedProjectionTuning {
            columns: Some(64),
            indexed: true,
            ..full.clone()
        };
        let point = shape(1);
        let (full_bytes, full_flops) = estimated_point_work(&full.unit_work(&statics), &point);
        let (short_bytes, short_flops) =
            estimated_point_work(&shortlist.unit_work(&statics), &point);
        assert_eq!(full_flops, 2.0 * 131_072.0 * 4096.0);
        assert_eq!(short_flops, 2.0 * 64.0 * 4096.0);
        assert!((full_flops / short_flops - 2048.0).abs() < 1e-9);
        assert!(short_bytes * 1000.0 < full_bytes);
    }

    #[test]
    fn attention_cache_scales_with_sequence_count_and_kv_codec() {
        let dense_codec =
            magnitude_state::KvCodec::Dense.spec(DType::BF16, 128, 128);
        let affine_codec =
            magnitude_state::KvCodec::AffineK8V4.spec(DType::BF16, 128, 128);
        let dense_bpt = dense_codec.bytes_per_head().unwrap() as u64;
        let affine_bpt = affine_codec.bytes_per_head().unwrap() as u64;
        assert_eq!(dense_bpt, 512);
        assert!(affine_bpt < dense_bpt);

        let dense_work = UnitWork::AttentionCache {
            kv_heads: 8,
            group_size: 4,
            head_dim: 128,
            kv_bytes_per_head_token: dense_bpt,
        };
        let affine_work = UnitWork::AttentionCache {
            kv_heads: 8,
            group_size: 4,
            head_dim: 128,
            kv_bytes_per_head_token: affine_bpt,
        };
        let verify_pt = PointShape {
            label: "m8_s1_c1024".into(),
            weight: 1.0,
            terms: vec![(0, 1.0)],
            rows: 8,
            sequences: 1,
            context: Some(1024),
            class: None,
        };
        let decode_pt = PointShape {
            label: "m8_s8_c1024".into(),
            sequences: 8,
            ..verify_pt.clone()
        };
        let (verify_bytes, verify_flops) = estimated_point_work(&dense_work, &verify_pt);
        let (decode_bytes, decode_flops) = estimated_point_work(&dense_work, &decode_pt);
        let (affine_decode_bytes, affine_decode_flops) =
            estimated_point_work(&affine_work, &decode_pt);
        // 8 independent decode histories read ~8x the KV cache of 1 verify history.
        assert!(decode_bytes > verify_bytes * 7.5);
        assert!((decode_flops - verify_flops).abs() / verify_flops < 0.01);
        assert!(affine_decode_bytes < decode_bytes * 0.6);
        assert_eq!(affine_decode_flops, decode_flops);
    }

    #[test]
    fn recurrent_and_state_space_price_matrix_state_traffic() {
        let bf16 = Element::bf16();
        let make_rec = |width: u64| {
            let shape = recurrent::RecurrentShape {
                key_heads: 8,
                value_heads: 16,
                width,
                value_width: width,
                householder_steps: 1,
                convolution_width: 4,
                decay_width: 1,
                scopes: Vec::new(),
            };
            let state = recurrent::RecurrentState {
                recurrent_norm: bf16,
                activation: bf16,
                shape,
                epsilon: 1e-6,
            };
            recurrent::RecurrentStepTuning(state)
        };
        let empty = BTreeMap::new();
        let rec_128 = make_rec(128).unit_work(&empty);
        let rec_256 = make_rec(256).unit_work(&empty);
        let (bytes_128, flops_128) = estimated_point_work(&rec_128, &shape(1));
        let (bytes_256, flops_256) = estimated_point_work(&rec_256, &shape(1));
        assert!(
            bytes_128 >= (2u64 << 20) as f64,
            "NV=16, W=128 FP32 state matrix R+W must be >= 2 MiB, got {bytes_128}"
        );
        assert!((bytes_256 / bytes_128 - 4.0).abs() < 0.05);
        assert!((flops_256 / flops_128 - 4.0).abs() < 0.05);

        let make_ssm = |state_dim: u64| {
            let shape = crate::operators::state_space::StateSpaceShape {
                hidden: 2048,
                heads: 16,
                head_width: 64,
                state: state_dim,
                groups: 1,
                convolution_width: 4,
                norm_heads: 16,
            };
            let inner = state_space::StateSpaceState {
                activation: bf16,
                shape,
                scopes: Vec::new(),
            };
            state_space::StateSpaceStepTuning(inner)
        };
        let ssm_64 = make_ssm(64).unit_work(&empty);
        let ssm_128 = make_ssm(128).unit_work(&empty);
        let (ssm_bytes_64, ssm_flops_64) = estimated_point_work(&ssm_64, &shape(1));
        let (ssm_bytes_128, ssm_flops_128) = estimated_point_work(&ssm_128, &shape(1));
        assert!(ssm_bytes_128 > ssm_bytes_64 * 1.9);
        assert!(ssm_flops_128 > ssm_flops_64 * 1.9);
    }
}

/// Shift local `deadline` and any outer `cutoff` by mandatory `census_elapsed`
/// so mandatory canonical formation never starves optional challenger search.
fn advance_budgets_by_census(
    deadline: &mut Duration,
    cutoff: &mut Option<Instant>,
    census_elapsed: Duration,
) {
    *deadline += census_elapsed;
    if let Some(cutoff) = cutoff {
        *cutoff += census_elapsed;
    }
}

/// Additive bounded grace window granted to a follow-up `recount()` wave
/// when Wave 1 exhausted its budget and left stale `follows` dependants
/// (at most 10% of the budget, capped at 6 s). Never subtracted from Wave 1.
fn recount_grace_for(budget: Duration) -> Duration {
    (budget / 10).min(Duration::from_secs(6))
}

/// Effective optional-search budget on `started`'s clock: takes the earlier of
/// the local `deadline` (extended by `census_elapsed`) and any outer `cutoff`
/// shared across ranks (likewise shifted by `census_elapsed`).
fn optional_search_budget(
    started: Instant,
    deadline: Duration,
    cutoff: Option<Instant>,
) -> Duration {
    match cutoff {
        Some(cutoff) => deadline.min(cutoff.saturating_duration_since(started)),
        None => deadline,
    }
}

#[cfg(test)]
mod cutoff_tests {
    use super::*;

    #[test]
    fn expired_outer_cutoff_after_census_yields_zero_remaining_optional_budget() {
        use allocation::Clock;
        let now = Instant::now();
        // Started 12s ago: 5s mandatory census + 7s post-census search already elapsed.
        let started = now - Duration::from_secs(12);
        let census_elapsed = Duration::from_secs(5);
        let mut deadline = Duration::from_secs(60);
        let mut cutoff = Some(started + Duration::from_secs(6));
        advance_budgets_by_census(&mut deadline, &mut cutoff, census_elapsed);
        assert_eq!(deadline, Duration::from_secs(65));
        assert_eq!(cutoff, Some(started + Duration::from_secs(11)));
        let budget = optional_search_budget(started, deadline, cutoff);
        let clock = Elapsed(started);
        assert_eq!(
            budget.saturating_sub(clock.now()),
            Duration::ZERO,
            "expired shifted outer cutoff after post-census search must leave zero optional budget"
        );
    }

    #[test]
    fn census_elapsed_is_excluded_from_cutoff_preserving_optional_budget() {
        use allocation::Clock;
        let now = Instant::now();
        // Started 10s ago and spent the entire 10s in mandatory census, with a 4s outer cutoff.
        let started = now - Duration::from_secs(10);
        let census_elapsed = Duration::from_secs(10);
        let mut deadline = Duration::from_secs(60);
        let mut cutoff = Some(started + Duration::from_secs(4));
        advance_budgets_by_census(&mut deadline, &mut cutoff, census_elapsed);
        let budget = optional_search_budget(started, deadline, cutoff);
        let clock = Elapsed(started);
        let remaining = budget.saturating_sub(clock.now());
        assert!(
            remaining > Duration::from_secs(3) && remaining <= Duration::from_secs(4),
            "census_elapsed must be excluded from cutoff so optional search retains ~4s (got {remaining:?})"
        );
    }
}

#[cfg(test)]
mod tests;
