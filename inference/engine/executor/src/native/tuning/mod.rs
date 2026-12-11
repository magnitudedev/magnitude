//! Static entry specification descriptors and public API compatibility types.
//!
//! Legacy empirical auto-tuning (`Tuner`, search, census, benchmarking,
//! `allocation.rs`, `weights.rs`) has been removed: kernel scheduling is
//! owned solely by the Seismic compiler.

/// Implements [`EntryTuning::entry`] through an entry module's generated
/// `native_entry[_with]`.
macro_rules! generated_entry {
    ($module:ident, $this:ident => $elements:expr) => {
        fn entry(&self) -> seismic::BoundEntry<Self::Entry> {
            let $this = self;
            $module::native_entry_with($elements)
        }
    };
    ($module:ident) => {
        fn entry(&self) -> seismic::BoundEntry<Self::Entry> {
            $module::native_entry()
        }
    };
}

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
pub(crate) mod workload;

pub use precision::{NumericalProfile, ResolvedNumericalProfile};
pub use record::Receipt;
pub use trace::{TRACE_SCHEMA, TracedWork, TuningTrace};

use crate::{ArtifactComponent, ArtifactComponentKind, ModelLoadPlan, Stored, WeightPlan};
use magnitude_artifacts::{Package, gguf::GgufArtifact};
use magnitude_family_contracts::{
    InputNorm, ModelDefinition, Operator, OutputForm, ResidualForm, Sublayer, WeightKind,
    WeightRole, WeightScope,
};
use seismic::{
    BuildError, Configuration, Device, SearchSettings, SearchStop, Standing, Tensor, TuningTime,
};
use std::collections::BTreeMap;
use std::time::Duration;

pub const TUNING_ROWS: [u64; 13] = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096];
pub const TUNING_CONTEXTS: [u64; 5] = [0, 256, 4096, 16384, 65536];
pub const ROTATION_LAYERS: usize = 4;
pub const SEARCH_VERSION: u32 = 47;
pub const STANDARD_TUNING_BUDGET: Duration = Duration::from_secs(60);
pub const SEARCH_SETTINGS: SearchSettings = SearchSettings { error_rate: 0.05 };
pub const MIN_SAMPLE_SECONDS: f64 = 0.0002;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum UnpreparedUnits {
    Report,
    ServeDefaults,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TuningSettings {
    pub budget: Duration,
    pub fresh: bool,
}

impl TuningSettings {
    pub const STANDARD: Self = Self {
        budget: STANDARD_TUNING_BUDGET,
        fresh: false,
    };
}

#[derive(Clone, Debug, PartialEq)]
pub struct PointShape {
    pub label: String,
    pub weight: f64,
    pub terms: Vec<(usize, f64)>,
    pub rows: u64,
    pub sequences: u64,
    pub context: Option<u64>,
    pub class: Option<String>,
}

impl PointShape {
    pub fn cost(&self) -> f64 {
        match self.context {
            Some(context) => (self.rows * (self.rows + context)) as f64,
            None => self.rows as f64,
        }
    }
}

pub fn row_points(limits: TuningLimits) -> Vec<PointShape> {
    TUNING_ROWS
        .into_iter()
        .filter(|&rows| rows <= limits.max_rows.max(1))
        .map(|rows| PointShape {
            label: format!("m{rows}"),
            weight: 1.0,
            terms: Vec::new(),
            rows,
            sequences: 1,
            context: None,
            class: None,
        })
        .collect()
}

pub fn attention_points(limits: TuningLimits) -> Vec<PointShape> {
    row_points(limits)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TuningLimits {
    pub max_rows: u64,
    pub max_pass_rows: u64,
    pub max_projected_rows: u64,
    pub context_tokens: u64,
    pub image_cells: u64,
}

impl TuningLimits {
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

/// Static specification of one prepared kernel entry (element bindings +
/// model-derived static dimensions).
pub(crate) trait EntryTuning: Clone + 'static {
    type Entry: seismic::Entry;

    fn bindings(&self) -> String;

    fn statics(&self, model: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String>;

    fn entry(&self) -> seismic::BoundEntry<Self::Entry>;
}

/// Where weight bytes can be read from (retained for `TuningContext` API compatibility).
pub trait TuningWeightSource {
    fn source_bytes(&self, weight: &WeightPlan, leading: bool) -> Result<Vec<u8>, String>;
    fn import_source(
        &self,
        charges: &seismic::Charges,
        weight: &WeightPlan,
        leading: bool,
    ) -> Result<Tensor, BuildError>;
}

impl TuningWeightSource for Package {
    fn source_bytes(&self, weight: &WeightPlan, leading: bool) -> Result<Vec<u8>, String> {
        let artifact = package_artifact(self, weight.component)?;
        let stored = Stored::of_plan(artifact, weight, leading).map_err(|error| error.to_string())?;
        let bytes = crate::programs::native_import::stored_source_bytes(&stored)
            .map_err(|error| error.to_string())?;
        crate::import_transforms::upload_bytes(weight, &stored, bytes)
    }

    fn import_source(
        &self,
        charges: &seismic::Charges,
        weight: &WeightPlan,
        leading: bool,
    ) -> Result<Tensor, BuildError> {
        let artifact = package_artifact(self, weight.component)?;
        let stored = Stored::of_plan(artifact, weight, leading).map_err(|error| error.to_string())?;
        Ok(crate::resources::filled_import(weight, &stored, charges)?)
    }
}

fn package_artifact(
    package: &Package,
    component: ArtifactComponent,
) -> Result<&GgufArtifact, String> {
    let artifact = match component.kind {
        ArtifactComponentKind::Target => package.target(),
        ArtifactComponentKind::Projector => package
            .projector()
            .ok_or("the package has no projector artifact")?,
        ArtifactComponentKind::Draft => package
            .draft()
            .ok_or("the package has no draft artifact")?,
    };
    if artifact.identity() != component.identity {
        return Err("the package artifact differs from the planned component".into());
    }
    Ok(artifact)
}

pub struct ZeroTuningWeights;

impl TuningWeightSource for ZeroTuningWeights {
    fn source_bytes(&self, weight: &WeightPlan, _leading: bool) -> Result<Vec<u8>, String> {
        let count = crate::planning::elements(&weight.shape)
            .ok_or_else(|| "weight element count overflows".to_owned())?;
        let bytes = weight
            .upload
            .canonical_byte_len(&[count])
            .map_err(|error| error.to_string())?;
        Ok(vec![
            0;
            usize::try_from(bytes).map_err(|_| "weight bytes exceed usize")?
        ])
    }

    fn import_source(
        &self,
        charges: &seismic::Charges,
        weight: &WeightPlan,
        _leading: bool,
    ) -> Result<Tensor, BuildError> {
        let count = crate::planning::elements(&weight.shape)
            .ok_or_else(|| "weight element count overflows".to_owned())?;
        Ok(Tensor::zeros(charges, weight.upload, &[count])?)
    }
}

pub(crate) fn weight_plan(
    load: &ModelLoadPlan,
    scope: WeightScope,
    kind: WeightKind,
) -> Result<&WeightPlan, String> {
    let role = WeightRole { scope, kind };
    if let Some(resident) = load.expert_bank().and_then(|bank| bank.resident_plan(role)) {
        return Ok(resident);
    }
    load.planned_weights()
        .find(|weight| weight.role == role)
        .ok_or_else(|| format!("weight {role:?} is absent from the load plan"))
}

fn decode_stack(load: &ModelLoadPlan, scope: WeightScope, kind: WeightKind) -> Option<WeightPlan> {
    let bank = load.expert_bank()?;
    let (_, layer) = bank.layer(scope)?;
    let plan = bank.resident_plan(WeightRole { scope, kind })?;
    let whole = *plan.shape.first()?;
    let slots = bank.slots.max(layer.selected);
    (slots < whole).then_some(())?;
    Some(plan.leading(slots).expect("a banked stack divides into its bank's slots"))
}

pub(crate) fn experts_text(read: u64, layer: u64) -> String {
    match read < layer {
        true => ",S=bank".to_owned(),
        false => String::new(),
    }
}

pub(crate) fn decode_experts(
    load: &ModelLoadPlan,
    scopes: &[WeightScope],
    kinds: &[WeightKind],
    experts: u64,
) -> u64 {
    scopes
        .iter()
        .flat_map(|scope| kinds.iter().filter_map(|kind| decode_stack(load, *scope, *kind)))
        .map(|stack| stack.shape[0])
        .fold(experts, u64::min)
}

pub(crate) fn request_history_rows(
    model: &ModelInputs<'_>,
    codec: magnitude_state::KvCodec,
    window: Option<u64>,
) -> Result<u64, String> {
    let layout =
        magnitude_state::ModelStateLayout::derive(&model.definition.decoder, &[], codec, 0)?;
    let context =
        usize::try_from(model.limits.context_tokens).map_err(|_| "context exceeds usize")?;
    let max_advance = usize::try_from(model.limits.max_rows).map_err(|_| "rows exceed usize")?;
    let granule = crate::planning::state_granule(&layout, context, max_advance)?;
    let geometry = layout
        .target_history
        .iter()
        .find(|domain| match (domain, window) {
            (magnitude_state::HistoryDomainLayout::Token { .. }, None) => true,
            (magnitude_state::HistoryDomainLayout::Window { rows, .. }, Some(window)) => {
                *rows as u64 == window
            }
            _ => false,
        })
        .ok_or_else(|| "target history domain is absent from state layout".to_owned())?
        .geometry(&layout.target_history, context, max_advance, granule)
        .map_err(|error| error.to_string())?;
    geometry
        .span_limit
        .checked_mul(geometry.page_rows)
        .map(|rows| rows as u64)
        .ok_or_else(|| "a request's history rows overflow".to_owned())
}

#[derive(Clone, Debug, PartialEq)]
pub enum TuningEvent {
    Compiling { completed: usize, total: usize },
    Progress { completed: usize, total: usize },
    WorkStarted { entry: &'static str, stage: seismic::Stage },
    Started { entry: &'static str, bindings: String, points: usize },
    Surveyed { entry: &'static str, bindings: String, progress: seismic::SurveyProgress },
    Mandatory {
        entry: &'static str,
        bindings: String,
        began_seconds: f64,
        forming_seconds: f64,
        publishing_seconds: f64,
    },
    Untuned { programs: usize, forming_seconds: f64 },
    Stage(StageRecord),
    Published {
        entry: &'static str,
        bindings: String,
        forecast_seconds: Option<f64>,
        began_seconds: f64,
        actual_seconds: f64,
    },
    Finished(TunedEntry),
    Budget(BudgetReport),
    Unprepared {
        entry: &'static str,
        bindings: String,
        statics: BTreeMap<String, u64>,
    },
    Pinned {
        entry: &'static str,
        bindings: String,
        statics: BTreeMap<String, u64>,
        choice: PinnedChoice,
        configuration: Configuration,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PinnedChoice {
    Replayed,
    Defaults,
    NotReplayed,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TuningCounts {
    pub measured: usize,
    pub programs: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FormedAhead {
    pub priced_seconds: f64,
    pub unpriced_operations: usize,
    pub actual_seconds: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RefusedOffer {
    pub unit: String,
    pub stage: seismic::Stage,
    pub priced_seconds: f64,
    pub reason: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BudgetReport {
    pub budget_seconds: f64,
    pub used_seconds: f64,
    pub settling_seconds: f64,
    pub unused_seconds: f64,
    pub overrun_seconds: f64,
    pub stages: usize,
    pub refused: Vec<RefusedOffer>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StageRecord {
    pub entry: &'static str,
    pub bindings: String,
    pub statics: BTreeMap<String, u64>,
    pub share: f64,
    pub stage: seismic::Stage,
    pub counts: Option<TuningCounts>,
    pub priced_seconds: f64,
    pub unpriced: usize,
    pub forecast_seconds: Option<f64>,
    pub began_seconds: f64,
    pub actual_seconds: f64,
    pub searching_seconds: f64,
    pub interrupted: bool,
    pub formed: Option<FormedAhead>,
    pub spent: seismic::Spent,
    pub raises: Vec<seismic::measure::Raise>,
    pub publishing_seconds: f64,
    pub promoted: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoomNow {
    pub device_bytes: u64,
    pub host_bytes: u64,
    pub host_shared: bool,
}

pub trait TuningRoom {
    fn now(&self, device: &Device) -> RoomNow;
    fn release(&self) -> crate::platform::ReleaseRate;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TuningOrigin {
    Searched,
    Stored,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TunedEntry {
    pub entry: &'static str,
    pub bindings: String,
    pub receipt: Receipt,
    pub overall: Configuration,
    pub statics: BTreeMap<String, u64>,
    pub origin: TuningOrigin,
    pub qualified: bool,
    pub stop: Option<SearchStop>,
    pub coverage: Option<seismic::CoverageCheck>,
    pub progress: Option<SearchProgress>,
    pub measured: usize,
    pub excluded: usize,
    pub rejections: usize,
    pub first_rejection: Option<String>,
    pub seconds: f64,
    pub time: TuningTime,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SearchProgress {
    pub share: f64,
    pub stages: usize,
    pub standing: Standing,
}

pub trait TuningObserver {
    fn event(&self, event: &TuningEvent);

    fn needs_receipts(&self) -> bool {
        true
    }
}

pub struct UnreportedTuning;

impl TuningObserver for UnreportedTuning {
    fn event(&self, _event: &TuningEvent) {}

    fn needs_receipts(&self) -> bool {
        false
    }
}

#[derive(Clone, Copy)]
pub struct TuningContext<'a> {
    pub definition: &'a ModelDefinition,
    pub weights: &'a dyn TuningWeightSource,
    pub observer: &'a dyn TuningObserver,
    pub cache: Option<&'a crate::kernel_cache::KernelCache>,
    pub numerical_profile: &'a ResolvedNumericalProfile,
    pub settings: TuningSettings,
}

/// Model geometry inputs from which entry static dimensions derive.
#[derive(Clone, Copy)]
pub(crate) struct ModelInputs<'a> {
    pub definition: &'a ModelDefinition,
    pub limits: TuningLimits,
    pub load: &'a ModelLoadPlan,
}

impl ModelInputs<'_> {
    pub fn operator(&self, scopes: &[WeightScope]) -> Result<&Operator, String> {
        let scope = *scopes
            .first()
            .ok_or("a tuning case needs at least one layer")?;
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

    pub fn join(&self, scopes: &[WeightScope]) -> Result<(u64, u64), String> {
        match self.sublayer(scopes)? {
            Some((
                Sublayer {
                    output: OutputForm::Scatter,
                    ..
                },
                residual,
            )) => {
                let geometry = crate::operators::streams::StreamsGeometry::from_residual(
                    self.definition.decoder.hidden,
                    residual,
                )
                .map_err(|error| error.to_string())?
                .ok_or("the sublayer has a single residual stream")?;
                Ok((geometry.streams, geometry.join_width()))
            }
            _ => Ok((1, 0)),
        }
    }

    pub fn input_form(&self, scopes: &[WeightScope], width: u64) -> Result<(u64, u64), String> {
        match self.sublayer(scopes)? {
            Some((
                Sublayer {
                    input: input @ InputNorm::HyperConnectionMix(_),
                    ..
                },
                _,
            )) => {
                let source =
                    crate::operators::sublayer_source(input).map_err(|error| error.to_string())?;
                let [(_, parts), (_, norm)] = source.form().dimensions(width);
                Ok((parts, norm))
            }
            _ => Ok((1, width)),
        }
    }

    pub fn readout_form(&self, scope: WeightScope, width: u64) -> Result<(u64, u64), String> {
        let form = match scope {
            WeightScope::Target => crate::operators::InputForm::exit(&self.definition.decoder),
            WeightScope::HeadBlock(index) => {
                let block = self
                    .definition
                    .head
                    .as_ref()
                    .and_then(|head| head.blocks.get(index as usize))
                    .ok_or("head readout scope is absent")?;
                crate::operators::InputForm::read(matches!(
                    block.residual,
                    magnitude_family_contracts::ResidualForm::HyperConnections(_)
                ))
            }
            _ => crate::operators::InputForm::SINGLE,
        };
        let [(_, parts), (_, norm)] = form.dimensions(width);
        Ok((parts, norm))
    }

    pub fn weight_shape(&self, scope: WeightScope, kind: WeightKind) -> Result<Vec<u64>, String> {
        Ok(weight_plan(self.load, scope, kind)?.shape.clone())
    }

    pub fn scale_extent(&self, scope: WeightScope, kind: WeightKind) -> Result<u64, String> {
        Ok(weight_plan(self.load, scope, kind)?.scale_extent())
    }

    pub fn packing(&self, scope: WeightScope, kind: WeightKind) -> Result<u64, String> {
        Ok(weight_plan(self.load, scope, kind)?.bound)
    }
}

pub(super) fn host_room() -> u64 {
    seismic::host_sample().supply.total()
}

pub(super) fn compile_wave_price(before: u64, lowest: Option<u64>, threads: usize) -> Option<u64> {
    let fell = before.checked_sub(lowest?).filter(|fell| *fell > 0)?;
    Some(fell / threads.max(1) as u64)
}
