//! Executor hardware cost projection backed by [`seismic::DevicePhysics`].
//!
//! [`seismic::DevicePhysics`] is the single authoritative empirical hardware
//! model, calibrated once per `(Identity, HARDWARE_PROBE_REV)` when a device
//! opens via zero-NVRTC/zero-glslang micro-probes (`seismic::hardware_profile`)
//! and persisted in the artifact store. [`ExecutorCosts`] projects directly
//! from those calibrated physics observations (DRAM bandwidth, matrix/vector
//! FLOPs, and per-launch dispatch/submission overhead) without running any
//! duplicate standing GPU kernel sweep.
//!
//! During a measurement job (`Walks::walk`), the already-opened device's
//! calibrated `DevicePhysics` scalars are recorded as five lightweight
//! `Record::Measured` entries in the kernel cache's `RecordStore<PointKey>` so
//! read-only callers (`ExecutorCosts::stored`) and isolated test caches can
//! reconstruct `ExecutorCosts` without opening a device.
//!
//! This module also hosts [`Walks`] — the shared measurement runner for
//! non-physics machine and load measurements (`StorageCosts`, `MemoryCosts`,
//! `TierCopyCosts`, `ConvertForm`, `SiteRequest`, `VolumeCosts`, and optional
//! `MachineLine`).

use super::demand::{element_of, format_of};
use super::requests::JobDeadlines;
use super::streaming_costs::ConvertForm;
use super::AssessmentError;
use crate::planning::RecordTensors;
use crate::{resident_element, resident_elements, resident_layout, ExecutionPath};
use magnitude_artifacts::gguf::Encoding;
use magnitude_cost_model::Census;
use magnitude_family_contracts::ScaledActivations;
use magnitude_kernels::entries::{dense_output, repack_weight};
use magnitude_state::{HistoryEncoding, KvCodec};
use seismic::kernel::{
    CertifiedTensor, DispatchError, KernelEntry, MeasurementBatch, MeasurementContext,
    MeasurementKernel, RowRegime,
};
use seismic::measure::pricing::{
    self, DepthLadder, Figures, Format, HistoryFigure, Layout, PriceError, Rates, RowSlopeLine,
    Storage, Work,
};
use seismic::measure::{Attempt, Measure, Outcome, Record, RecordStore, Timing, Unformed};
use seismic::{
    AccessPathId, CallError, DType, Device, DeviceTopology, Element, Executor, Identity,
    KernelIdentity, Measurer, NativeKind, Point, PointKey, Tensor,
};
use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

/// The format used as the resident reference weight representation (Qwen3.5-9B at Q4_K).
const CHAIN_FORMAT: Encoding = Encoding::Q4K;

/// The representation `backend` keeps [`CHAIN_FORMAT`] weights resident as.
pub(super) fn chain_element(backend: seismic::BackendName) -> Option<Element> {
    resident_element(
        CHAIN_FORMAT,
        ScaledActivations::Rounded,
        HIDDEN,
        DType::BF16,
        resident_layout(ExecutionPath::Native, backend),
    )
}

/// Every element a load on `backend` holds weights resident as
/// ([`resident_elements`]) that can represent the reference shape.
pub(super) fn measured_formats(backend: seismic::BackendName) -> Vec<Element> {
    resident_elements(resident_layout(ExecutionPath::Native, backend))
        .into_iter()
        .filter(|format| format.canonical_byte_len(&[HIDDEN, HIDDEN]).is_ok())
        .collect()
}

/// The history layouts whose decode attention is represented: every codec
/// whose history a native attention entry reads (`HistoryEncoding::Dense`
/// and `Affine`); rotated K4/V4 has none, so no load stores it.
pub const HISTORY_LAYOUTS: [KvCodec; 2] = [KvCodec::Dense, KvCodec::AffineK8V4];

/// Reference hidden width (Qwen3.5-9B: H = 4096).
const HIDDEN: u64 = 4096;

/// Reference feature width reported on projected [`WeightRate`] and [`MatrixCosts`].
const REFERENCE_FEATURES_GPU: u64 = 16384;

/// The seconds of sampling assessment's standing points
/// ([`super::requests::standing`]) share, whatever the machine and however
/// many points it has: a budget, not a bar.
pub const MEASUREMENT_SECONDS: f64 = 10.0;

/// The fewest samples any persisted assessment point takes before its budget
/// may stop sampling, so a stored median never collapses to a single noisy
/// sample.
const MIN_MEDIAN_SAMPLES: usize = 3;

/// The depths a history layout's ladder covers, in tokens, from below the
/// shortest context a model serves to 256K, doubling.
pub const HISTORY_DEPTHS: [u64; 6] = [8192, 16384, 32768, 65536, 131072, 262144];

/// How many times the largest cache serving it a rotation spans (sized
/// beyond the cache, spec §2.10), shared by host memory sweeps and machine line.
pub(super) const CACHE_MULTIPLE: u64 = 4;

/// The least cache a path is bounded by: 256 MiB, the largest memory-side
/// cache shipping (AMD MI300X's Infinity Cache).
const UNREPORTED_CACHE: u64 = 256 << 20;

/// The reference attention geometry (Qwen3.5-9B's): key/value heads and head width.
const KV_HEADS: u64 = 4;
const ROTARY_PAIRS: u64 = 32;
const STATIC_WIDTH: u64 = 192;
const HEAD_WIDTH: u64 = 2 * ROTARY_PAIRS + STATIC_WIDTH;

/// Number of `DevicePhysics` summary records stored per executor
/// (`dram_stream`, `matrix_flops`, `launch`, `step_pipelined`, `step_round_trip`).
const PHYSICS_POINTS: usize = 5;

/// Reference work sizes used to encode calibrated `DevicePhysics` rates into
/// duration-based `Record::Measured(Timing)` entries so rate inversion and
/// scaled test fixtures preserve exact physical units (at 1 ms synthetic
/// timing: 300 GB/s DRAM, 20 TFLOP/s matrix, ~3.9 us launch, 50 us pipelined
/// step, 150 us round-trip step).
const PHYSICS_REF_BYTES: f64 = 300e6;
const PHYSICS_REF_FLOPS: f64 = 20e9;
const PHYSICS_REF_LAUNCHES: f64 = 256.0;
const PHYSICS_REF_PIPELINED_STEPS: f64 = 20.0;
const PHYSICS_REF_ROUND_TRIP_STEPS: f64 = 20.0 / 3.0;

/// One measured cost: its median, the interval its samples reached (none
/// when too few bound one) and their count.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeasuredCost {
    pub value: f64,
    pub interval: Option<(f64, f64)>,
    pub samples: u32,
}

impl MeasuredCost {
    /// `units` over each of `timing`'s times: a rate, its interval from the
    /// times' (the slowest time bounds it below).
    pub(super) fn rate(units: f64, timing: &Timing) -> Self {
        Self {
            value: units / timing.median,
            interval: timing
                .interval
                .map(|(fastest, slowest)| (units / slowest, units / fastest)),
            samples: timing.samples,
        }
    }
}

/// The weight rate of one format along one allocation route of the
/// executor's placements: one of its storage kinds (`seismic::NativeKind`).
#[derive(Clone, Debug, PartialEq)]
pub struct WeightRate {
    /// Weight bytes per second along the route.
    pub bytes_per_second: MeasuredCost,
    /// Reference feature width.
    pub features: u64,
}

/// One allocation route's weight rates: the activation dtype's `A`, which
/// every estimate reads (rows, state and uploads along it), and each other
/// format's read along it.
#[derive(Clone, Debug, PartialEq)]
pub struct RouteCosts<A = Option<WeightRate>> {
    pub route: NativeKind,
    /// The activation dtype's (bf16) rate.
    pub activation: A,
    /// Each other format's rates.
    pub formats: Vec<(Element, FormatRates)>,
}

/// A format's rates along one route: its pilot's and its rate streaming from memory.
#[derive(Clone, Debug, PartialEq)]
pub struct FormatRates {
    pub pilot: WeightRate,
    pub streamed: Option<WeightRate>,
}

/// The matrix throughput of one format.
#[derive(Clone, Debug, PartialEq)]
pub struct MatrixCosts {
    /// FLOPs per second.
    pub flops: MeasuredCost,
    /// Reference feature width.
    pub features: u64,
}

/// What decode attention costs over one history layout, its history in device
/// storage along its first route: one sequence's call at each rung of its
/// ladder, the `i`th at [`HISTORY_DEPTHS`]`[i]` tokens.
#[derive(Clone, Debug, PartialEq)]
pub struct HistoryCosts {
    layout: KvCodec,
    /// The history bytes one token of the layout holds.
    per_token: u64,
    rungs: Vec<MeasuredCost>,
}

impl HistoryCosts {
    /// `layout`'s costs from the `rungs` of its ladder, at most one at each of
    /// [`HISTORY_DEPTHS`].
    pub fn new(layout: KvCodec, rungs: Vec<MeasuredCost>) -> Result<Self, ExecutorCostsError> {
        assert!(
            rungs.len() <= HISTORY_DEPTHS.len(),
            "a ladder has a rung at each of its depths at most"
        );
        Ok(Self {
            layout,
            per_token: token_bytes(layout)?,
            rungs,
        })
    }

    /// The codec the history is stored in.
    pub fn layout(&self) -> KvCodec {
        self.layout
    }

    /// Each rung: its depth in tokens and one call's seconds there.
    pub fn rungs(&self) -> impl Iterator<Item = (u64, &MeasuredCost)> {
        HISTORY_DEPTHS.into_iter().zip(&self.rungs)
    }

    /// The ladder its rungs make ([`DepthLadder`]), each rung's time at least
    /// that of every rung below it.
    pub fn ladder(&self) -> Option<DepthLadder> {
        DepthLadder::new(
            self.per_token,
            self.rungs().map(|(depth, cost)| (depth, cost.value)),
        )
    }
}

/// One storage kind's placement as the routes of its paths, in order: at
/// least one, as an executor that places none of a kind has no costs.
#[derive(Clone, Debug, PartialEq)]
pub struct Placement {
    pub first: NativeKind,
    pub rest: Vec<NativeKind>,
}

impl Placement {
    /// A placement along `route` alone.
    pub fn along(route: NativeKind) -> Self {
        Self {
            first: route,
            rest: Vec::new(),
        }
    }
}

/// The physical storage domain a measurement point allocates in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoreScope {
    /// Confined to a specific native memory kind on the executor.
    NativeKind(u32),
    /// General executor allocation under `contract` (`DeviceOnly`, `Upload`, `Shared`).
    Contract(seismic::Contract),
    /// Host system RAM (CPU/volume/host-memory points).
    HostRam,
    /// Transfer points that allocate both device and host buffers (`TierCopy`).
    DeviceAndHost,
}

const STORAGE_POINT_KEY: &str = "storage";
const ROUTE_POINT_KEY: &str = "route";

/// Derive the [`StoreScope`] encoded by a cost-point [`PointKey`].
pub fn cost_point_store_scope(key: &PointKey) -> StoreScope {
    if let Some(route_id) = key
        .point
        .get(ROUTE_POINT_KEY)
        .and_then(|&id| u32::try_from(id).ok())
    {
        return StoreScope::NativeKind(route_id);
    }
    if let Some(storage_id) = key.point.get(STORAGE_POINT_KEY).copied() {
        for storage in Storage::ALL {
            if storage as u64 == storage_id {
                return StoreScope::Contract(contract(storage));
            }
        }
    }
    StoreScope::Contract(seismic::Contract::DeviceOnly)
}

pub const fn contract(storage: Storage) -> seismic::Contract {
    match storage {
        Storage::Device => seismic::Contract::DeviceOnly,
        Storage::Upload => seismic::Contract::Upload,
        Storage::Host => seismic::Contract::Shared,
    }
}

/// The placement of each operand storage kind.
#[derive(Clone, Debug, PartialEq)]
pub struct Placements {
    pub device: Placement,
    pub upload: Placement,
    pub host: Placement,
}

impl Placements {
    /// Non-activation weights are read from device memory and the expert
    /// bank's host tier. A native kind covering both is represented only once.
    fn reads_weights(&self, route: NativeKind) -> bool {
        [&self.device, &self.host]
            .into_iter()
            .any(|placement| placement.first == route || placement.rest.contains(&route))
    }

    /// The placement of `storage`.
    pub fn of(&self, storage: Storage) -> &Placement {
        match storage {
            Storage::Device => &self.device,
            Storage::Upload => &self.upload,
            Storage::Host => &self.host,
        }
    }
}

/// A figure absent from an executor's measured profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Derived {
    /// The activation dtype's rate along a route other than device
    /// storage's first.
    ActivationRate(NativeKind),
    /// A format's rate streaming along a route of device storage's
    /// placement.
    WeightRate(NativeKind, Element),
    /// The activation dtype's matrix throughput.
    ActivationMatrix,
    /// The decode form's row line (4-row and 8-row GEMV slope and intercept).
    DecodeLine,
    /// A format's matrix throughput.
    MatrixThroughput(Element),
    /// A history layout's costs at the depths past its last rung read.
    History(KvCodec),
}

/// How a step reached ended without a figure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cannot {
    /// Its point is recorded unobtainable.
    Point,
    /// It failed outside any point's timing.
    Failed,
}

/// A figure that could not be read.
#[derive(Clone, Debug, PartialEq)]
pub struct Unobtainable {
    pub figure: Derived,
    /// The step that ended.
    pub step: String,
    pub cannot: Cannot,
    pub reason: String,
}

impl fmt::Display for Unobtainable {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let cannot = match self.cannot {
            Cannot::Point => "its point is recorded unobtainable",
            Cannot::Failed => "it failed",
        };
        write!(
            formatter,
            "{:?} cannot be read: step {} ended ({cannot}): {}",
            self.figure, self.step, self.reason
        )
    }
}

/// A required figure of an executor's cost profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Required {
    /// The launch cost.
    Launch,
    /// The step costs, pipelined and round trip.
    Step,
    /// The composition chain.
    Composition,
}

/// Composition chain timing and reference layer calls
/// ([`ExecutorCosts::composition`]).
#[derive(Clone, Debug, PartialEq)]
pub struct ChainCost {
    pub timing: Timing,
    pub layers: u64,
    pub calls: Vec<Work>,
}

/// Hardware cost profile on one executor, projected from calibrated
/// [`seismic::DevicePhysics`].
#[derive(Clone, Debug, PartialEq)]
pub struct ExecutorCosts {
    /// Each storage kind's placement as the routes of its paths, in order:
    /// its weight rate is the slowest of theirs.
    pub placements: Placements,
    /// Device storage's first route, the activation dtype's rate along it.
    pub first: RouteCosts<WeightRate>,
    /// Every other route of the placements.
    pub routes: Vec<RouteCosts>,
    /// The activation dtype's (bf16) matrix throughput.
    pub activation_matrix: Option<MatrixCosts>,
    /// The decode form's row line.
    pub decode_line: Option<RowSlopeLine>,
    /// Each other format's matrix throughput.
    pub matrices: Vec<(Element, MatrixCosts)>,
    /// The dense history's costs.
    pub dense: HistoryCosts,
    /// The affine K8/V4 history's costs.
    pub affine: HistoryCosts,
    /// The composition chain reference ([`Self::composition`]).
    pub chain: ChainCost,
    /// Device seconds of one call inside a sealed graph.
    pub launch_seconds: MeasuredCost,
    /// Host seconds per run beyond its device time, runs queued back to back
    /// (decode with lookahead).
    pub step_pipelined_seconds: MeasuredCost,
    /// Host seconds of one submit and wait beyond its device time (decode
    /// without lookahead).
    pub step_round_trip_seconds: MeasuredCost,
    /// Figures that could not be obtained.
    pub unobtainable: Vec<Unobtainable>,
}

impl ExecutorCosts {
    /// The device seconds of one call inside a sealed graph.
    pub fn launch(&self) -> f64 {
        self.launch_seconds.value
    }

    /// The composition ratio: the chain's time over its calls as the costs
    /// price them alone, at one row and its depth, each a launch.
    pub fn composition(&self) -> Result<MeasuredCost, AssessmentError> {
        let depth = u32::try_from(HISTORY_DEPTHS[0])
            .map_err(|_| AssessmentError::Demand("the chain's depth exceeds u32".into()))?;
        let formats = self
            .chain
            .calls
            .iter()
            .flat_map(Work::formats)
            .collect::<Vec<_>>();
        let layouts = self
            .chain
            .calls
            .iter()
            .filter_map(Work::layout)
            .collect::<Vec<_>>();
        let priced = self.chain.layers as f64
            * pricing::calls_seconds(&self.chain.calls, &self.rates(&formats, &layouts), depth)?;
        let timing = self.chain.timing;
        Ok(MeasuredCost {
            value: timing.median / priced,
            interval: timing
                .interval
                .map(|(low, high)| (low / priced, high / priced)),
            samples: timing.samples,
        })
    }

    /// The rates on one route. A pilot prices the measurement request, never
    /// the sustained stream.
    fn route(&self, route: NativeKind) -> (Option<f64>, &[(Element, FormatRates)]) {
        if route == self.first.route {
            return (
                Some(self.first.activation.bytes_per_second.value),
                &self.first.formats,
            );
        }
        let costs = self
            .routes
            .iter()
            .find(|costs| costs.route == route)
            .expect("every route of the placements has its costs");
        (
            costs.activation.as_ref().map(|rate| rate.bytes_per_second.value),
            &costs.formats,
        )
    }

    pub fn route_rate(&self, route: NativeKind, format: Element) -> Option<f64> {
        let (activation, formats) = self.route(route);
        let rate = if format == Element::bf16() {
            activation?
        } else {
            formats
                .iter()
                .find(|(read, _)| *read == format)?
                .1
                .streamed
                .as_ref()?
                .bytes_per_second
                .value
        };
        (rate.is_finite() && rate > 0.).then_some(rate)
    }

    /// Whether every route of `storage`'s placement has its activation
    /// dtype's rate read.
    pub fn reads_along(&self, storage: Storage) -> bool {
        let placement = self.placements.of(storage);
        std::iter::once(&placement.first)
            .chain(&placement.rest)
            .all(|&route| {
                route == self.first.route
                    || self
                        .routes
                        .iter()
                        .any(|costs| costs.route == route && costs.activation.is_some())
            })
    }

    /// Why a route of `storage`'s placement has no activation rate read
    /// ([`Self::reads_along`]).
    pub fn unobtainable_along(&self, storage: Storage) -> Option<&Unobtainable> {
        let placement = self.placements.of(storage);
        std::iter::once(&placement.first)
            .chain(&placement.rest)
            .find_map(|&route| {
                self.unobtainable
                    .iter()
                    .find(|unread| unread.figure == Derived::ActivationRate(route))
            })
    }

    /// The bytes per second of `format` in `storage`: the slowest rate of
    /// its placement's paths, since a load's bytes may lie along any of
    /// them.
    pub fn weight_rate(&self, storage: Storage, format: Element) -> Option<f64> {
        let placement = self.placements.of(storage);
        placement.rest.iter().try_fold(
            self.route_rate(placement.first, format)?,
            |slowest, route| Some(slowest.min(self.route_rate(*route, format)?)),
        )
    }

    /// Throughput of this representation in the matrix regime.
    pub fn matrix_flops(&self, format: Element) -> Option<f64> {
        let matrix = if format == Element::bf16() {
            self.activation_matrix.as_ref()?
        } else {
            &self.matrices.iter().find(|(read, _)| *read == format)?.1
        };
        let rate = matrix.flops.value;
        (rate.is_finite() && rate > 0.).then_some(rate)
    }

    /// The figures absent from this profile, of every format `backend` measures
    /// ([`measured_formats`]).
    pub fn derived(&self, backend: seismic::BackendName) -> Vec<Derived> {
        let others = measured_formats(backend)
            .into_iter()
            .filter(|format| *format != Element::bf16())
            .collect::<Vec<_>>();
        let rates = std::iter::once(self.first.route)
            .chain(self.routes.iter().map(|costs| costs.route))
            .filter(|&route| self.placements.reads_weights(route))
            .flat_map(|route| {
                let (_, formats) = self.route(route);
                others
                    .iter()
                    .filter(|format| {
                        !formats
                            .iter()
                            .any(|(read, rates)| read == *format && rates.streamed.is_some())
                    })
                    .map(move |format| Derived::WeightRate(route, *format))
            });
        let matrices = others
            .iter()
            .filter(|format| {
                self.matrices
                    .iter()
                    .all(|(measured, _)| measured != *format)
            })
            .map(|format| Derived::MatrixThroughput(*format));
        let activations = self
            .routes
            .iter()
            .filter(|costs| costs.activation.is_none())
            .map(|costs| Derived::ActivationRate(costs.route));
        let histories = [&self.dense, &self.affine]
            .into_iter()
            .filter(|history| history.rungs.len() < HISTORY_DEPTHS.len())
            .map(|history| Derived::History(history.layout));
        let unread = self
            .activation_matrix
            .is_none()
            .then_some(Derived::ActivationMatrix);
        let decode_line = self.decode_line.is_none().then_some(Derived::DecodeLine);
        activations
            .chain(rates)
            .chain(unread)
            .chain(decode_line)
            .chain(histories)
            .chain(matrices)
            .collect()
    }

    /// The decode attention costs of history stored as `layout`; error for a
    /// layout no native attention entry reads, which no load stores.
    pub fn history(&self, layout: KvCodec) -> Result<&HistoryCosts, AssessmentError> {
        match layout.spec(DType::BF16, 1, 1).encoding() {
            HistoryEncoding::Dense => Ok(&self.dense),
            HistoryEncoding::Affine => Ok(&self.affine),
            HistoryEncoding::Unsupported => Err(AssessmentError::Demand(format!(
                "no native attention entry reads {} history",
                layout.identity()
            ))),
        }
    }

    /// `layout`'s history figure ([`HistoryFigure`]): its ladder's line
    /// ([`HistoryCosts::ladder`]), scaled up by the slowest route of device
    /// storage's placement against its first route.
    fn history_figure(&self, layout: Layout) -> Result<HistoryFigure, PriceError> {
        let codec = HISTORY_CODECS
            .into_iter()
            .find(|codec| codec.identity() == layout.0)
            .unwrap_or_else(|| panic!("invariant violated: no history codec is {layout:?}"));
        let history = self.history(codec).map_err(|error| match error {
            AssessmentError::Demand(reason) => PriceError::History(reason),
            other => PriceError::History(other.to_string()),
        })?;
        let missing = || PriceError::WeightRate {
            storage: Storage::Device,
            format: format_of(Element::bf16()),
        };
        let along = self
            .route_rate(self.placements.device.first, Element::bf16())
            .ok_or_else(missing)?;
        let placed = self
            .weight_rate(Storage::Device, Element::bf16())
            .ok_or_else(missing)?;
        let ladder = history.ladder().ok_or_else(|| {
            PriceError::History(format!(
                "history {layout:?} needs measurements at two depths"
            ))
        })?;
        Ok(HistoryFigure {
            ladder,
            slowdown: placed / along,
        })
    }

    /// The rates of `formats` and `layouts` beside the activation dtype's
    /// (bf16), each format's in every storage ([`Self::weight_rate`],
    /// [`Self::matrix_flops`]) and each layout's history figure.
    pub fn rates(&self, formats: &[Format], layouts: &[Layout]) -> Rates {
        let activation = format_of(Element::bf16());
        let mut read = vec![activation];
        for &format in formats {
            if !read.contains(&format) {
                read.push(format);
            }
        }
        let mut history = Vec::<(Layout, Result<HistoryFigure, PriceError>)>::new();
        for &layout in layouts {
            if history.iter().all(|(priced, _)| *priced != layout) {
                history.push((layout, self.history_figure(layout)));
            }
        }
        Rates {
            activation,
            weights: Storage::ALL
                .iter()
                .flat_map(|&storage| {
                    read.iter().filter_map(move |&format| {
                        self.weight_rate(storage, element_of(format))
                            .map(|rate| (storage, format, rate))
                    })
                })
                .collect(),
            flops: read
                .iter()
                .filter_map(|&format| {
                    self.matrix_flops(element_of(format))
                        .map(|rate| (format, rate))
                })
                .collect(),
            history,
            launch: self.launch(),
            decode: self.decode_line,
        }
    }

    /// The figures the launches of `censuses` are priced at: the rates of
    /// their formats and layouts ([`Self::rates`]), the composition ratio
    /// ([`Self::composition`]) and the step costs.
    pub fn figures(&self, censuses: &[&Census]) -> Figures {
        let formats = censuses
            .iter()
            .flat_map(|census| census.formats())
            .collect::<Vec<_>>();
        let layouts = censuses
            .iter()
            .flat_map(|census| census.layouts())
            .collect::<Vec<_>>();
        Figures {
            rates: self.rates(&formats, &layouts),
            composition: self
                .composition()
                .map(|composition| composition.value)
                .map_err(|error| match error {
                    AssessmentError::Price(error) => error,
                    AssessmentError::Demand(reason) => PriceError::Composition(reason),
                    other => PriceError::Composition(other.to_string()),
                }),
            step_pipelined: self.step_pipelined_seconds.value,
            step_round_trip: self.step_round_trip_seconds.value,
        }
    }

    /// Whether the costs read host storage's routes, the link line's
    /// ([`Self::reads_along`], [`Self::unobtainable_along`]).
    pub fn host_reads(&self) -> super::Priced<magnitude_cost_model::HostReads> {
        match (
            self.reads_along(Storage::Host),
            self.unobtainable_along(Storage::Host),
        ) {
            (true, _) if self.placements.host == self.placements.device => {
                super::Priced::Measured(magnitude_cost_model::HostReads::Unified)
            }
            (true, _) => super::Priced::Measured(magnitude_cost_model::HostReads::Read),
            (false, Some(unread)) => super::Priced::Measured(
                magnitude_cost_model::HostReads::Unobtainable(unread.to_string()),
            ),
            (false, None) => super::Priced::Pending(super::PendingPrices::standing(
                super::PointRequest::Costs(super::CostWalk::Required),
            )),
        }
    }

    /// Derive [`ExecutorCosts`] directly from calibrated [`seismic::DevicePhysics`]
    /// without running any duplicate standing GPU kernel sweep.
    pub fn from_physics(
        topology: &DeviceTopology,
        executor: &Executor,
        physics: &seismic::DevicePhysics,
    ) -> Result<Self, ExecutorCostsError> {
        let dram_rate = physics_dram_rate(physics);
        let matrix_flops = physics_matrix_flops(physics);
        let launch_seconds = physics_launch_seconds(physics);
        let (step_pipelined, step_round_trip) = physics_step_seconds(physics, launch_seconds);
        build_executor_costs(
            topology,
            executor,
            dram_rate,
            matrix_flops,
            launch_seconds,
            step_pipelined,
            step_round_trip,
        )
    }

    /// The costs `store`'s records give `executor`, reading the calibrated
    /// `DevicePhysics` records without opening a device or compiling any kernel.
    pub fn stored(
        topology: &DeviceTopology,
        executor: &Executor,
        store: &dyn RecordStore<PointKey>,
    ) -> Result<StoredCosts, ExecutorCostsError> {
        retraced(topology, executor, store)
    }

    /// Peak device memory room reserved for a measurement job running
    /// `requests` beside a resident model (`requests`' explicit demand plus
    /// measurement worker process overhead). `PointRequest::Costs` consumes
    /// zero device backings and zero compiled walk kernels because it projects
    /// directly from `DevicePhysics`.
    pub fn room(
        topology: &DeviceTopology,
        executor: &Executor,
        requests: &super::Outstanding,
    ) -> Result<u64, ExecutorCostsError> {
        let (backings, kernels) = Self::backings(topology, executor, requests)?;
        let process = crate::planning::measurement_process_bytes(
            executor,
            kernels,
            topology.shared_ranges_lie_in_device_memory(executor),
        )
        .map_err(ExecutorCostsError::new)?;
        backings
            .checked_add(process)
            .ok_or_else(|| ExecutorCostsError::new("measurement room overflows u64"))
    }

    /// Device backing bytes and kernel count required by `requests`
    /// ([`Self::room`]).
    fn backings(
        _topology: &DeviceTopology,
        executor: &Executor,
        requests: &super::Outstanding,
    ) -> Result<(u64, u64), ExecutorCostsError> {
        let programs = requests.programs();
        let demand = super::PointRequest::demand(executor, requests.requests())?;
        Ok((demand.device, programs.kernels()))
    }
}

/// Every history codec a load can store.
const HISTORY_CODECS: [KvCodec; 3] = [KvCodec::Dense, KvCodec::AffineK8V4, KvCodec::RotatedK4V4];

/// Why executor costs could not be measured or derived.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutorCostsError {
    pub message: String,
    /// Structured memory-capacity refusal `(required, available)` preserved from
    /// `seismic::TensorError`, `seismic::CallError`, `seismic::kernel::DispatchError`,
    /// or `seismic::ExecutionError`, when the failure came from an allocation
    /// refusal rather than a permanent hardware or kernel incompatibility.
    pub capacity_refusal: Option<(u64, u64)>,
    /// Whether this failure came from a terminal logical-device loss
    /// (`seismic::ExecutionError::DeviceLost`), meaning the logical device is
    /// dead and no further measurement points in this job may be attempted.
    pub device_lost: bool,
}

impl ExecutorCostsError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            capacity_refusal: None,
            device_lost: false,
        }
    }

    pub fn with_capacity_refusal(
        message: impl Into<String>,
        capacity_refusal: Option<(u64, u64)>,
    ) -> Self {
        Self {
            message: message.into(),
            capacity_refusal,
            device_lost: false,
        }
    }

    pub fn with_device_lost(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            capacity_refusal: None,
            device_lost: true,
        }
    }

    pub fn with_failure_metadata(
        message: impl Into<String>,
        capacity_refusal: Option<(u64, u64)>,
        device_lost: bool,
    ) -> Self {
        Self {
            message: message.into(),
            capacity_refusal,
            device_lost,
        }
    }

    pub fn capacity_refusal(&self) -> Option<(u64, u64)> {
        self.capacity_refusal
    }

    pub fn is_device_lost(&self) -> bool {
        self.device_lost
    }
}

impl fmt::Display for ExecutorCostsError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for ExecutorCostsError {}

/// Cause wrapped into an [`ExecutorCostsError`] by [`failed`] or [`told`],
/// preserving structured [`seismic::ExecutionError::capacity_refusal`] and
/// [`seismic::ExecutionError::is_device_lost`] across point construction and
/// timing boundaries instead of erasing to `String`.
pub(super) trait FailureCause: fmt::Display {
    fn capacity_refusal(&self) -> Option<(u64, u64)> {
        None
    }

    fn is_device_lost(&self) -> bool {
        false
    }
}

impl FailureCause for seismic::TensorError {
    fn capacity_refusal(&self) -> Option<(u64, u64)> {
        self.capacity_refusal()
    }

    fn is_device_lost(&self) -> bool {
        self.is_device_lost()
    }
}

impl FailureCause for CallError {
    fn capacity_refusal(&self) -> Option<(u64, u64)> {
        self.capacity_refusal()
    }

    fn is_device_lost(&self) -> bool {
        self.is_device_lost()
    }
}

impl FailureCause for seismic::ExecutionError {
    fn capacity_refusal(&self) -> Option<(u64, u64)> {
        self.capacity_refusal()
    }

    fn is_device_lost(&self) -> bool {
        self.is_device_lost()
    }
}

impl FailureCause for DispatchError {
    fn capacity_refusal(&self) -> Option<(u64, u64)> {
        match self {
            Self::Execution(error) => error.capacity_refusal(),
            Self::ResultAllocation { error, .. } => error.capacity_refusal(),
            _ => None,
        }
    }

    fn is_device_lost(&self) -> bool {
        match self {
            Self::Execution(error) => error.is_device_lost(),
            Self::ResultAllocation { error, .. } => error.is_device_lost(),
            _ => false,
        }
    }
}

impl FailureCause for ExecutorCostsError {
    fn capacity_refusal(&self) -> Option<(u64, u64)> {
        self.capacity_refusal()
    }

    fn is_device_lost(&self) -> bool {
        self.is_device_lost()
    }
}

impl FailureCause for seismic::kernel::CompilationError {}
impl FailureCause for seismic::measure::StoreError {}
impl FailureCause for seismic::TransferError {
    fn capacity_refusal(&self) -> Option<(u64, u64)> {
        match self {
            Self::Execution(error) => error.capacity_refusal(),
            _ => None,
        }
    }

    fn is_device_lost(&self) -> bool {
        match self {
            Self::Execution(error) => error.is_device_lost(),
            _ => false,
        }
    }
}
impl FailureCause for seismic_io::Error {}
impl FailureCause for magnitude_artifacts::Error {}
impl FailureCause for magnitude_state::LayoutError {}
impl FailureCause for magnitude_batching::PackError {}
impl FailureCause for magnitude_cost_model::LineError {}
impl FailureCause for std::num::TryFromIntError {}
impl FailureCause for std::io::Error {}
impl FailureCause for String {}
impl FailureCause for &str {}

pub(super) fn failed(what: &str) -> impl Fn(&dyn FailureCause) -> ExecutorCostsError + '_ {
    move |error| {
        ExecutorCostsError::with_failure_metadata(
            format!("{what}: {error}"),
            error.capacity_refusal(),
            error.is_device_lost(),
        )
    }
}

/// What the stored records give of an executor's costs.
#[derive(Clone, Debug, PartialEq)]
pub enum StoredCosts {
    /// Every required figure is stored.
    Complete {
        costs: ExecutorCosts,
        /// The records the costs were derived from: the evidence they are a
        /// function of.
        records: Vec<(PointKey, Record)>,
        /// Whether a later point no record holds is still to be measured.
        pending: bool,
    },
    /// A required physics record is absent from the store.
    Missing(PointKey),
}

impl StoredCosts {
    /// [`Self::outstanding`] of a retrace's verdict: an error is a terminal
    /// one (recorded unobtainable, which plans as unavailable), so a job has
    /// nothing to measure of it.
    pub fn outstanding_of(stored: &Result<Self, ExecutorCostsError>) -> Option<CostWalk> {
        match stored {
            Ok(stored) => stored.outstanding(),
            Err(_) => None,
        }
    }

    /// The first part of the walk with a point no record holds; none once the
    /// `DevicePhysics` records are stored.
    pub fn outstanding(&self) -> Option<CostWalk> {
        match self {
            Self::Missing(_) => Some(CostWalk::Required),
            Self::Complete { pending: true, .. } => Some(CostWalk::Whole),
            Self::Complete { pending: false, .. } => None,
        }
    }

    /// The executor's costs in their [`Priced`] state, owning the mapping from
    /// missing required costs to [`PointRequest::Costs`].
    pub fn priced(stored: Result<Self, ExecutorCostsError>) -> super::Priced<ExecutorCosts> {
        match stored {
            Ok(Self::Complete { costs, .. }) => super::Priced::Measured(costs),
            Ok(Self::Missing(_)) => super::Priced::Pending(super::PendingPrices::standing(
                super::PointRequest::Costs(CostWalk::Required),
            )),
            Err(error) => super::Priced::Unavailable(error.to_string()),
        }
    }
}

/// Cost-walk scope retained for protocol and request compatibility.
/// `Required` records the calibrated `DevicePhysics` summary; `Whole` is a
/// retired no-op alias that requires no additional sweep points.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum CostWalk {
    Required,
    Whole,
}

/// The number of `DevicePhysics` summary points recorded for a cost request.
pub(super) fn walk_points(
    _topology: &DeviceTopology,
    _executor: &Executor,
    _part: CostWalk,
) -> Result<usize, ExecutorCostsError> {
    Ok(PHYSICS_POINTS)
}

/// What a measurement job did ([`super::requests::measure`]).
#[derive(Debug)]
pub struct Measurement {
    /// Why a request's measuring ended before its end where no visited
    /// point's outcome says.
    pub ended: Vec<ExecutorCostsError>,
    /// Why a figure could not be read outside its points' timings.
    pub failures: Vec<ExecutorCostsError>,
    /// What the job's points were made from (background convert formation),
    /// released once the job is reported.
    pub held: Held,
}

/// Background kernel formation handle kept alive until the job ends.
pub struct Held {
    _programs: Option<Formed>,
}

/// A job's convert programs and the thread forming them, which ends with the job.
struct Formed {
    programs: Programs,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Drop for Formed {
    fn drop(&mut self) {
        self.programs.formation.close();
        if let Some(thread) = self.thread.take() {
            thread
                .join()
                .expect("the formation thread ends by returning");
        }
    }
}

impl fmt::Debug for Held {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("Held")
    }
}

pub(super) fn named(values: &[(&str, u64)]) -> BTreeMap<String, u64> {
    values
        .iter()
        .map(|(name, value)| ((*name).to_owned(), *value))
        .collect()
}

/// A checked entry and the specialization used by both measurement and lookup.
pub(super) struct Formation<E: KernelEntry> {
    spec: E::Spec,
}

impl<E: KernelEntry> Clone for Formation<E> {
    fn clone(&self) -> Self {
        Self::new(self.spec.clone())
    }
}

impl<E: KernelEntry> Formation<E> {
    pub(super) fn new(spec: E::Spec) -> Self {
        Self { spec }
    }

    /// Stored records can be read without opening a device. The subject
    /// supplies hardware and driver identity. The workload supplies the
    /// compiler build, source, typed bindings and precision.
    pub(super) fn identity(
        &self,
        backend: seismic::BackendName,
        tensor_ops: bool,
    ) -> KernelIdentity {
        KernelIdentity::of_spec::<E>(&self.spec, backend, tensor_ops)
    }

    pub(super) fn form(
        &self,
        device: &Device,
        rows: Option<(u64, u64)>,
    ) -> Result<MeasurementKernel<E>, ExecutorCostsError> {
        let regime = rows
            .and_then(|(low, high)| {
                [RowRegime::Decode, RowRegime::Verify, RowRegime::Prefill]
                    .into_iter()
                    .find(|regime| {
                        regime
                            .served_row_range()
                            .is_some_and(|range| range.contains(&low) && range.contains(&high))
                    })
            })
            .unwrap_or_default();
        let context = match rows {
            Some((low, high)) if low == high => u32::try_from(low)
                .ok()
                .map(MeasurementContext::for_rows)
                .unwrap_or_default(),
            _ => MeasurementContext::default(),
        };
        device
            .prepare_measurement_kernel_with_context::<E>(&self.spec, regime, context)
            .map_err(|error| failed(E::ENTRY_NAME)(&error))
    }
}

/// Every convert kernel a measurement job forms in the background.
#[derive(Clone)]
pub(super) struct ProgramSet {
    converts: Vec<(ConvertForm, RecordTensors<Formation<repack_weight::Entry>>)>,
}

impl ProgramSet {
    /// Prepared contracts, one per conversion plane.
    fn kernels(&self) -> u64 {
        self.converts
            .iter()
            .map(|(_, programs)| programs.iter().count() as u64)
            .sum()
    }

    /// A set holding only `converts`.
    pub(super) fn converts(converts: &[ConvertForm]) -> Self {
        let converts = converts.iter().map(|&form| (form, form.repacks())).collect();
        Self { converts }
    }

    fn form(&self, device: &Device) -> Formed {
        let host = matches!(
            device
                .topology()
                .physical_device(device.info().physical())
                .map(|physical| physical.identity()),
            Some(seismic::PhysicalIdentity::Host { .. })
        );
        let programs = Programs {
            converts: self
                .converts
                .iter()
                .map(|(form, _)| (*form, Pending::new()))
                .collect(),
            formation: Arc::default(),
            host,
        };
        let (set, device, forming) = (self.clone(), device.clone(), programs.clone());
        let measuring = seismic::threads::Submitter::here();
        let thread = seismic::threads::spawn("measurement-formation", move || {
            let indices: Vec<usize> = (0..set.converts.len()).collect();
            let formed = measuring.run(|| {
                seismic::Workers::of_the_host().each(&indices, |&index| {
                    let Some(_compiling) = forming.formation.begin() else {
                        return;
                    };
                    forming.form_convert(&set, &device, index);
                });
            });
            if let Err(panic) = formed {
                forming.abandon(&panic);
            }
        })
        .expect("the host starts the formation thread");
        Formed {
            programs,
            thread: Some(thread),
        }
    }
}

/// The job's convert kernels as formed on the job's device.
#[derive(Clone)]
struct Programs {
    converts: Vec<(
        ConvertForm,
        Arc<Pending<Result<RecordTensors<MeasurementKernel<repack_weight::Entry>>, ExecutorCostsError>>>,
    )>,
    formation: Arc<Compiles>,
    host: bool,
}

impl Programs {
    fn form_convert(&self, set: &ProgramSet, device: &Device, index: usize) {
        let (form, programs) = &set.converts[index];
        let formed = form
            .record
            .zip(programs.as_ref())
            .try_map(|_, (tensor, program)| {
                let kernel = program.form(device, None)?;
                for converted in [1, super::streaming_costs::CONVERTED_RECORDS] {
                    let (_, stored_ext) = tensor.stored_tensor(converted);
                    let (_, resident_ext) = tensor.resident_tensor(converted);
                    kernel
                        .warm_shapes(
                            &[("source", &stored_ext), ("destination", &resident_ext)],
                            &[],
                            None,
                        )
                        .map_err(|error| failed(repack_weight::Entry::ENTRY_NAME)(&error))?;
                }
                Ok(kernel)
            });
        self.converts[index].1.set(formed);
    }

    fn touches_host(&self, host: bool) -> bool {
        host || self.host
    }

    fn quiet(&self, host: bool) -> Option<Quiet> {
        self.touches_host(host).then(|| self.formation.hold())
    }

    fn abandon(&self, panic: &seismic::threads::Panic) {
        for (_, convert) in &self.converts {
            convert.abandon(panic);
        }
        self.formation.abandon(panic);
    }
}

/// A value one thread sets once and others wait for.
struct Pending<T> {
    value: std::sync::OnceLock<T>,
    abandoned: std::sync::OnceLock<seismic::threads::Panic>,
    lock: std::sync::Mutex<()>,
    ready: std::sync::Condvar,
}

impl<T> Pending<T> {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            value: std::sync::OnceLock::new(),
            abandoned: std::sync::OnceLock::new(),
            lock: std::sync::Mutex::new(()),
            ready: std::sync::Condvar::new(),
        })
    }

    fn set(&self, value: T) {
        let _ = self.value.set(value);
        let _held = self.lock.lock().expect("pending lock poisoned");
        self.ready.notify_all();
    }

    fn abandon(&self, panic: &seismic::threads::Panic) {
        let _ = self.abandoned.set(panic.clone());
        let _held = self.lock.lock().expect("pending lock poisoned");
        self.ready.notify_all();
    }

    fn wait(&self) -> &T {
        let mut held = self.lock.lock().expect("pending lock poisoned");
        loop {
            if let Some(value) = self.value.get() {
                return value;
            }
            if let Some(panic) = self.abandoned.get() {
                drop(held);
                panic.resume();
            }
            held = self.ready.wait(held).expect("pending lock poisoned");
        }
    }
}

/// The formation's compiles and the holds that keep it between programs
/// ([`Programs::quiet`]).
#[derive(Default)]
struct Compiles {
    state: std::sync::Mutex<CompilesState>,
    changed: std::sync::Condvar,
}

#[derive(Default)]
struct CompilesState {
    compiling: usize,
    held: usize,
    closed: bool,
    abandoned: Option<seismic::threads::Panic>,
}

impl Compiles {
    fn state(&self) -> std::sync::MutexGuard<'_, CompilesState> {
        self.state.lock().expect("formation lock poisoned")
    }

    fn begin(self: &Arc<Self>) -> Option<Compiling> {
        let mut state = self.state();
        loop {
            if let Some(panic) = state.abandoned.clone() {
                drop(state);
                panic.resume();
            }
            if state.closed {
                return None;
            }
            if state.held == 0 {
                state.compiling += 1;
                return Some(Compiling(Arc::clone(self)));
            }
            state = self.changed.wait(state).expect("formation lock poisoned");
        }
    }

    fn close(&self) {
        self.state().closed = true;
        self.changed.notify_all();
    }

    fn hold(self: &Arc<Self>) -> Quiet {
        let mut state = self.state();
        state.held += 1;
        let quiet = Quiet(Arc::clone(self));
        while state.compiling > 0 {
            if let Some(panic) = state.abandoned.clone() {
                drop(state);
                panic.resume();
            }
            state = self.changed.wait(state).expect("formation lock poisoned");
        }
        quiet
    }

    fn abandon(&self, panic: &seismic::threads::Panic) {
        self.state().abandoned = Some(panic.clone());
        self.changed.notify_all();
    }
}

struct Compiling(Arc<Compiles>);

impl Drop for Compiling {
    fn drop(&mut self) {
        self.0.state().compiling -= 1;
        self.0.changed.notify_all();
    }
}

struct Quiet(Arc<Compiles>);

impl Drop for Quiet {
    fn drop(&mut self) {
        self.0.state().held -= 1;
        self.0.changed.notify_all();
    }
}

/// What a job's caller is told of each point it visits, as soon as it is
/// known: what became of it, preserving structured failures (including
/// [`ExecutorCostsError::capacity_refusal`]).
pub type Visit<'a> = dyn FnMut(PointKey, Outcome<ExecutorCostsError, ExecutorCostsError>) + 'a;

fn told<E: FailureCause, G: FailureCause>(
    outcome: Outcome<E, G>,
) -> Outcome<ExecutorCostsError, ExecutorCostsError> {
    let wrap = |error: &dyn FailureCause| {
        ExecutorCostsError::with_failure_metadata(
            error.to_string(),
            error.capacity_refusal(),
            error.is_device_lost(),
        )
    };
    match outcome {
        Outcome::Loaded(record) => Outcome::Loaded(record),
        Outcome::Measured(timing) => Outcome::Measured(timing),
        Outcome::Skipped(reason) => Outcome::Skipped(reason),
        Outcome::Unformed(error) => Outcome::Unformed(wrap(&error)),
        Outcome::Unmade(error) => Outcome::Unmade(wrap(&error)),
        Outcome::Failed(error) => Outcome::Failed(wrap(&error)),
        Outcome::Expired => Outcome::Expired,
        Outcome::Store(error) => Outcome::Store(error),
    }
}

struct Records<'a> {
    executor: Identity,
    store: &'a dyn RecordStore<PointKey>,
}

struct Measured<'a, 'd> {
    records: Records<'a>,
    measurer: &'a mut Measurer,
    device: &'d Device,
    charges: &'d seismic::Charges,
    attempting: &'a mut dyn FnMut(&PointKey) -> Attempt,
    program_set: ProgramSet,
    programs: std::cell::OnceCell<Formed>,
    visit: &'a mut Visit<'a>,
    deadlines: JobDeadlines,
    sampled: f64,
    whose: Whose,
    left: usize,
    bounded: bool,
    device_lost: bool,
}

/// Whose points a job visits ([`super::requests::measure`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Whose {
    Standing,
    Loads,
}

impl Measured<'_, '_> {
    fn ends(&self) -> std::time::Instant {
        self.deadlines.ends()
    }

    fn within(&self) -> Measure {
        let left = self.left.max(1) as f64;
        let seconds = match self.whose {
            Whose::Standing => (MEASUREMENT_SECONDS - self.sampled).max(0.) / left,
            Whose::Loads => self.deadlines.remaining().as_secs_f64() / left,
        };
        let measure = Measure {
            stop: seismic::measure::Stop::Floor {
                error_rate: crate::MEASUREMENT_ERROR_RATE,
                seconds,
                floor: std::num::NonZeroUsize::new(MIN_MEDIAN_SAMPLES)
                    .expect("MIN_MEDIAN_SAMPLES is non-zero"),
            },
            min_sample_seconds: crate::MIN_SAMPLE_SECONDS,
        };
        if self.bounded {
            measure.bounded()
        } else {
            measure
        }
    }

    fn next(&mut self) -> (Measure, std::time::Instant) {
        let visit = (self.within(), self.ends());
        self.left = self.left.saturating_sub(1);
        visit
    }

    fn tell<E: FailureCause, G: FailureCause>(
        &mut self,
        key: PointKey,
        outcome: Outcome<E, G>,
        began: std::time::Instant,
        made: Option<std::time::Instant>,
    ) {
        let sampled_duration = made.map_or(std::time::Duration::ZERO, |made| made.elapsed());
        if !sampled_duration.is_zero() {
            self.deadlines.charge(sampled_duration);
        }
        let sampled = sampled_duration.as_secs_f64();
        if self.whose == Whose::Standing {
            self.sampled += sampled;
        }
        let spent: Option<(_, _, Option<&dyn fmt::Display>)> = match &outcome {
            Outcome::Loaded(_) => None,
            Outcome::Measured(timing) if timing.resolved() => {
                Some((timing.samples, "resolved", None))
            }
            Outcome::Measured(timing) => Some((timing.samples, "capped", None)),
            Outcome::Skipped(reason) => Some((0, "unobtainable", Some(reason))),
            Outcome::Unformed(error) => Some((0, "unobtainable", Some(error))),
            Outcome::Unmade(error) => Some((0, "failed", Some(error))),
            Outcome::Failed(error) => Some((0, "failed", Some(error))),
            Outcome::Store(error) => Some((0, "failed", Some(error))),
            Outcome::Expired => Some((0, "expired", None)),
        };
        if let Some((samples, ended, reason)) = spent {
            tracing::info!(
                whose = ?self.whose,
                configuration = ?key.configuration,
                point = ?key.point,
                seconds = began.elapsed().as_secs_f64(),
                sampled,
                samples,
                ended,
                reason = reason.map(tracing::field::display),
                "measurement point"
            );
        }
        if matches!(
            &outcome,
            Outcome::Unformed(error) | Outcome::Unmade(error) if error.is_device_lost()
        ) || matches!(&outcome, Outcome::Failed(error) if error.is_device_lost())
        {
            self.device_lost = true;
        }
        (self.visit)(key, told(outcome));
    }
}

/// The largest cache that can serve the executor's storage.
#[cfg(any(test, feature = "machine-line"))]
pub(super) fn largest_cache(topology: &DeviceTopology, executor: &Executor) -> u64 {
    cache_bound(
        topology
            .physical_device(executor.physical())
            .expect("an executor's device is of its revision"),
    )
}

/// The largest cache that can serve host memory
/// ([`super::streaming_costs::MemoryCosts`]).
pub(super) fn host_cache(topology: &DeviceTopology) -> u64 {
    cache_bound(topology.host_device())
}

fn cache_bound(physical: &seismic::PhysicalDevice) -> u64 {
    let cache = physical.cache();
    if cache.is_last_level && physical.memory() == seismic::DeviceMemory::Host {
        cache.bytes
    } else {
        cache.bytes.max(UNREPORTED_CACHE)
    }
}

/// The argument sets a rotation of calls each reading `bytes` takes so that
/// its bytes span [`CACHE_MULTIPLE`] times `cache`: at least two.
#[cfg(any(test, feature = "machine-line"))]
pub(super) fn rotation_sets(cache: u64, bytes: u64) -> u64 {
    (CACHE_MULTIPLE * cache).div_ceil(bytes.max(1)).max(2)
}

/// One allocation route of the executor's placements.
struct Route {
    route: NativeKind,
    #[cfg_attr(not(test), allow(dead_code))]
    capacity: u64,
}

fn along_capacity(topology: &DeviceTopology, paths: &[AccessPathId]) -> u64 {
    paths
        .iter()
        .map(|path| {
            let path = topology
                .access_path(*path)
                .expect("a placement's paths belong to its topology");
            let store = topology
                .store(path.store())
                .expect("a path's store belongs to its topology")
                .capacity()
                .value;
            path.grant()
                .map_or(store, |grant| grant.bytes.value.min(store))
        })
        .fold(0u64, u64::saturating_add)
}

fn kind_capacity(topology: &DeviceTopology, kind: &seismic::Kind) -> u64 {
    let along = along_capacity(topology, kind.paths());
    match kind.memory() {
        seismic::KindMemory::Heap { bytes, .. } => along.min(bytes),
        seismic::KindMemory::DeviceMemory | seismic::KindMemory::HostRam => along,
    }
}

fn routes_of<'a>(
    topology: &'a DeviceTopology,
    executor: &Executor,
    storage: Storage,
) -> Vec<&'a seismic::Kind> {
    let mut reached: Vec<AccessPathId> = Vec::new();
    let mut routes: Vec<&'a seismic::Kind> = Vec::new();
    for id in executor.placement(contract(storage)) {
        let kind = topology
            .kind(*id)
            .expect("a placement's kinds belong to its topology");
        if kind.paths().iter().any(|path| !reached.contains(path)) {
            reached.extend(kind.paths());
            routes.push(kind);
        } else if let Some(slot) = routes
            .iter_mut()
            .find(|existing| existing.paths() == kind.paths())
        {
            if kind_capacity(topology, kind) > kind_capacity(topology, slot) {
                *slot = kind;
            }
        }
    }
    routes
}

struct Routes {
    device: Route,
    others: Vec<Route>,
}

impl Routes {
    fn iter(&self) -> impl Iterator<Item = &Route> {
        std::iter::once(&self.device).chain(&self.others)
    }
}

impl Route {
    fn of(topology: &DeviceTopology, kind: &seismic::Kind) -> Self {
        Self {
            route: kind.native(),
            capacity: kind_capacity(topology, kind),
        }
    }

    fn all(
        topology: &DeviceTopology,
        executor: &Executor,
    ) -> Result<(Routes, Placements), ExecutorCostsError> {
        let placement = |storage: Storage| {
            let routes = routes_of(topology, executor, storage);
            let (first, rest) = routes.split_first().ok_or_else(|| {
                ExecutorCostsError::new(format!(
                    "executor {} places no {storage:?} storage",
                    executor.selector()
                ))
            })?;
            Ok::<_, ExecutorCostsError>(Placement {
                first: first.native(),
                rest: rest.iter().map(|kind| kind.native()).collect(),
            })
        };
        let placements = Placements {
            device: placement(Storage::Device)?,
            upload: placement(Storage::Upload)?,
            host: placement(Storage::Host)?,
        };
        let mut routes = Routes {
            device: Self::of(topology, routes_of(topology, executor, Storage::Device)[0]),
            others: Vec::new(),
        };
        for storage in Storage::ALL {
            for kind in routes_of(topology, executor, storage) {
                if !routes.iter().any(|known| known.route == kind.native()) {
                    routes.others.push(Self::of(topology, kind));
                }
            }
        }
        Ok((routes, placements))
    }
}

/// The arguments of one `dense_output` call (used by `streaming_costs::stall_gemv_point`).
pub(super) struct OutputCase {
    pub(super) residual: Tensor,
    pub(super) product: Tensor,
    pub(super) down: Tensor,
    pub(super) out_rows: Tensor,
    pub(super) out: Tensor,
}

impl OutputCase {
    pub(super) fn enqueue(
        &mut self,
        batch: &mut MeasurementBatch,
        kernel: &MeasurementKernel<dense_output::Entry>,
    ) -> Result<(), DispatchError> {
        let args = dense_output::Args {
            residual: &self.residual,
            inject: None,
            product: &self.product,
            down_weight: &self.down,
            out_rows: CertifiedTensor::host(&self.out_rows),
            down_scale: None,
            down_bound: None,
            out: &mut self.out,
        };
        let mut encoder = dense_output::Entry::bind_args(&args, None);
        encoder.push_dim("IN", 0);
        let rows = u32::try_from(self.product.extents()[0])
            .map_err(|_| DispatchError::SymEval("dense_output rows exceed u32".into()))?;
        batch.enqueue_encoded_with_context(kernel, &encoder, MeasurementContext::for_rows(rows))
    }
}

/// The identity row table of `rows` rows: every row advances.
pub(super) fn every_row(
    charges: &seismic::Charges,
    rows: u64,
) -> Result<Tensor, ExecutorCostsError> {
    let table = (0..rows as u32)
        .flat_map(u32::to_le_bytes)
        .collect::<Vec<_>>();
    let rows = Tensor::from_host(charges, Element::u32(), &[rows], &table)
        .map_err(|cause| failed("row table")(&cause))?;
    seismic::kernel::record_host_tensor_shadow(&rows, &table);
    Ok(rows)
}

/// The plane elements and widths per head of `layout`'s history.
fn planes(layout: KvCodec) -> Result<Vec<(Element, u64)>, ExecutorCostsError> {
    let spec = layout.spec(DType::BF16, HEAD_WIDTH as usize, HEAD_WIDTH as usize);
    match spec.encoding() {
        HistoryEncoding::Dense => Ok(vec![(Element::bf16(), HEAD_WIDTH); 2]),
        HistoryEncoding::Affine => {
            let geometry = spec
                .affine_geometry()
                .map_err(|cause| failed("affine history")(&cause))?;
            Ok(vec![
                (Element::u32(), geometry.key_codes as u64),
                (Element::f16(), geometry.key_coefficients as u64),
                (Element::u32(), geometry.value_codes as u64),
                (Element::f16(), geometry.value_coefficients as u64),
            ])
        }
        HistoryEncoding::Unsupported => Err(ExecutorCostsError::new(format!(
            "{} history has no native attention entry",
            layout.identity()
        ))),
    }
}

/// The history bytes one token of `layout` holds over the reference
/// key/value heads.
pub(super) fn token_bytes(layout: KvCodec) -> Result<u64, ExecutorCostsError> {
    planes(layout)?
        .iter()
        .try_fold(0u64, |total, (element, width)| {
            element
                .canonical_byte_len(&[KV_HEADS, *width])
                .map(|bytes| total + bytes)
                .map_err(|cause| failed("history planes")(&cause))
        })
}

/// Extract sustained DRAM/main-memory streaming bandwidth (bytes/second) from
/// calibrated [`seismic::DevicePhysics`].
fn physics_dram_rate(physics: &seismic::DevicePhysics) -> MeasuredCost {
    let sample = physics
        .memory()
        .dram_read()
        .unwrap_or_else(|| physics.memory().curve().interpolated_samples(u64::MAX));
    MeasuredCost {
        value: sample.nominal() * 1e9,
        interval: (sample.sample_count() > 1).then_some((sample.lo() * 1e9, sample.hi() * 1e9)),
        samples: sample.sample_count(),
    }
}

/// Extract floating-point matrix/compute throughput (FLOPs/second) from
/// calibrated [`seismic::DevicePhysics`], preferring the fastest legal
/// floating-point matrix atom and falling back to FP32 vector FMA throughput.
fn physics_matrix_flops(physics: &seismic::DevicePhysics) -> MeasuredCost {
    let is_fp_elem = |elem: &dyn fmt::Debug| {
        matches!(
            format!("{elem:?}").as_str(),
            "BF16" | "F16" | "F32" | "TF32"
        )
    };
    let best_matrix = physics
        .matrices()
        .iter()
        .filter(|m| is_fp_elem(&m.atom.a) && is_fp_elem(&m.atom.b))
        .map(|m| m.ops_per_ns)
        .max_by(|a, b| a.nominal().total_cmp(&b.nominal()));
    let sample = best_matrix.unwrap_or_else(|| physics.vector_f32_samples());
    MeasuredCost {
        value: sample.nominal() * 1e9,
        interval: (sample.sample_count() > 1).then_some((sample.lo() * 1e9, sample.hi() * 1e9)),
        samples: sample.sample_count(),
    }
}

/// Extract per-launch dispatch overhead (seconds) from calibrated
/// [`seismic::DevicePhysics`].
fn physics_launch_seconds(physics: &seismic::DevicePhysics) -> MeasuredCost {
    let sample = physics.launch_samples();
    MeasuredCost {
        value: sample.nominal() * 1e-9,
        interval: (sample.sample_count() > 1)
            .then_some((sample.lo() * 1e-9, sample.hi() * 1e-9)),
        samples: sample.sample_count(),
    }
}

/// Extract pipelined and round-trip step submission overheads (seconds) from
/// calibrated [`seismic::DevicePhysics::submission_physics`], falling back to
/// `launch_seconds` when distinct queue-commit timings are not recorded.
fn physics_step_seconds(
    physics: &seismic::DevicePhysics,
    launch_seconds: MeasuredCost,
) -> (MeasuredCost, MeasuredCost) {
    let exec_key = physics.spec().default_executor_key();
    let sub = physics.submission_physics(&exec_key);
    let pipelined = sub
        .and_then(|s| s.graph_replay_us)
        .map(|m| MeasuredCost {
            value: (m.get().get() * 1e-6).max(0.0),
            interval: None,
            samples: 1,
        })
        .filter(|c| c.value.is_finite())
        .unwrap_or(launch_seconds);
    let round_trip = sub
        .and_then(|s| s.cmdbuf_commit_us)
        .map(|m| MeasuredCost {
            value: (m.get().get() * 1e-6).max(0.0),
            interval: None,
            samples: 1,
        })
        .filter(|c| c.value.is_finite())
        .unwrap_or(launch_seconds);
    (pipelined, round_trip)
}

fn physics_keys(identity: &Identity) -> [PointKey; PHYSICS_POINTS] {
    let key = |name: &str| PointKey {
        subject: seismic::PointSubject::executor(identity),
        kernels: Vec::new(),
        configuration: named(&[("device_physics", 1)]),
        point: named(&[(name, 1)]),
    };
    [
        key("dram_stream"),
        key("matrix_flops"),
        key("launch"),
        key("step_pipelined"),
        key("step_round_trip"),
    ]
}

fn rate_timing(units: f64, cost: MeasuredCost) -> Timing {
    Timing {
        median: units / cost.value,
        interval: cost.interval.map(|(lo, hi)| (units / hi, units / lo)),
        samples: cost.samples,
    }
}

fn scaled_timing(scale: f64, cost: MeasuredCost) -> Timing {
    Timing {
        median: cost.value * scale,
        interval: cost.interval.map(|(lo, hi)| (lo * scale, hi * scale)),
        samples: cost.samples,
    }
}

fn unscaled_cost(scale: f64, timing: &Timing) -> MeasuredCost {
    MeasuredCost {
        value: timing.median / scale,
        interval: timing.interval.map(|(low, high)| (low / scale, high / scale)),
        samples: timing.samples,
    }
}

fn physics_points(
    identity: &Identity,
    physics: &seismic::DevicePhysics,
) -> [(PointKey, Timing); PHYSICS_POINTS] {
    let [dram_key, matrix_key, launch_key, pipelined_key, round_trip_key] = physics_keys(identity);
    let dram = physics_dram_rate(physics);
    let matrix = physics_matrix_flops(physics);
    let launch = physics_launch_seconds(physics);
    let (step_pipelined, step_round_trip) = physics_step_seconds(physics, launch);
    [
        (dram_key, rate_timing(PHYSICS_REF_BYTES, dram)),
        (matrix_key, rate_timing(PHYSICS_REF_FLOPS, matrix)),
        (launch_key, scaled_timing(PHYSICS_REF_LAUNCHES, launch)),
        (
            pipelined_key,
            scaled_timing(PHYSICS_REF_PIPELINED_STEPS, step_pipelined),
        ),
        (
            round_trip_key,
            scaled_timing(PHYSICS_REF_ROUND_TRIP_STEPS, step_round_trip),
        ),
    ]
}

fn validate_positive_cost(cost: MeasuredCost, what: &str) -> Result<(), ExecutorCostsError> {
    if !cost.value.is_finite() || cost.value <= 0.0 {
        return Err(ExecutorCostsError::new(format!(
            "invalid {what}: {}",
            cost.value
        )));
    }
    Ok(())
}

/// Assemble a complete [`ExecutorCosts`] projection from calibrated
/// `DevicePhysics` scalars and topology placements.
fn build_executor_costs(
    topology: &DeviceTopology,
    executor: &Executor,
    dram_rate: MeasuredCost,
    matrix_flops: MeasuredCost,
    launch_seconds: MeasuredCost,
    step_pipelined_seconds: MeasuredCost,
    step_round_trip_seconds: MeasuredCost,
) -> Result<ExecutorCosts, ExecutorCostsError> {
    validate_positive_cost(dram_rate, "device DRAM bandwidth")?;
    validate_positive_cost(matrix_flops, "device matrix throughput")?;
    validate_positive_cost(launch_seconds, "device launch overhead")?;
    let (routes, placements) = Route::all(topology, executor)?;
    let backend = executor.backend();
    let features = match backend {
        seismic::BackendName::Cpu => HIDDEN,
        _ => REFERENCE_FEATURES_GPU,
    };
    let others: Vec<Element> = measured_formats(backend)
        .into_iter()
        .filter(|format| *format != Element::bf16())
        .collect();
    let rate_for = |bytes_per_second: MeasuredCost| WeightRate {
        bytes_per_second,
        features,
    };
    let format_rates_for = |route: NativeKind, bytes_per_second: MeasuredCost| {
        if !placements.reads_weights(route) {
            return Vec::new();
        }
        let weight_rate = rate_for(bytes_per_second);
        others
            .iter()
            .map(|&format| {
                (
                    format,
                    FormatRates {
                        pilot: weight_rate.clone(),
                        streamed: Some(weight_rate.clone()),
                    },
                )
            })
            .collect()
    };
    let first = RouteCosts {
        route: routes.device.route,
        activation: rate_for(dram_rate),
        formats: format_rates_for(routes.device.route, dram_rate),
    };
    let other_routes = routes
        .others
        .iter()
        .map(|route| RouteCosts {
            route: route.route,
            activation: Some(rate_for(dram_rate)),
            formats: format_rates_for(route.route, dram_rate),
        })
        .collect();
    let matrix_cost = MatrixCosts {
        flops: matrix_flops,
        features,
    };
    let matrices = others
        .iter()
        .map(|&format| (format, matrix_cost.clone()))
        .collect();
    let decode_line = Some(RowSlopeLine {
        fixed: 0.0,
        row: 1.0 / matrix_flops.value,
    });
    let history_for = |layout: KvCodec| -> Result<HistoryCosts, ExecutorCostsError> {
        let per_token = token_bytes(layout)? as f64;
        let rungs = HISTORY_DEPTHS
            .iter()
            .map(|&depth| MeasuredCost {
                value: launch_seconds.value + (depth as f64 * per_token) / dram_rate.value,
                interval: None,
                samples: dram_rate.samples,
            })
            .collect();
        HistoryCosts::new(layout, rungs)
    };
    let dense = history_for(KvCodec::Dense)?;
    let affine = history_for(KvCodec::AffineK8V4)?;
    let chain = ChainCost {
        timing: Timing {
            median: launch_seconds.value,
            interval: launch_seconds.interval,
            samples: launch_seconds.samples,
        },
        layers: 1,
        calls: vec![Work::default()],
    };
    Ok(ExecutorCosts {
        placements,
        first,
        routes: other_routes,
        activation_matrix: Some(matrix_cost),
        decode_line,
        matrices,
        dense,
        affine,
        chain,
        launch_seconds,
        step_pipelined_seconds,
        step_round_trip_seconds,
        unobtainable: Vec::new(),
    })
}

/// The executor `executor` names in `topology`, and its identity.
pub(super) fn executor_identity(
    topology: &DeviceTopology,
    executor: &Executor,
) -> Result<Identity, ExecutorCostsError> {
    topology.executor_identity(executor.id()).ok_or_else(|| {
        ExecutorCostsError::new(format!(
            "executor {} is not of the topology's revision",
            executor.selector()
        ))
    })
}

/// A measurement job's runner on one opened device ([`super::requests::measure`]).
pub(super) struct Walks<'a, 'd> {
    measured: Measured<'a, 'd>,
}

impl<'a, 'd> Walks<'a, 'd> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        measurer: &'a mut Measurer,
        device: &'d Device,
        charges: &'d seismic::Charges,
        store: &'a dyn RecordStore<PointKey>,
        deadlines: JobDeadlines,
        program_set: ProgramSet,
        attempting: &'a mut dyn FnMut(&PointKey) -> Attempt,
        visit: &'a mut Visit<'a>,
    ) -> Result<Self, ExecutorCostsError> {
        let topology = device.topology();
        let executor = device.info();
        let measured = Measured {
            records: Records {
                executor: executor_identity(topology, executor)?,
                store,
            },
            measurer,
            device,
            charges,
            attempting,
            program_set,
            programs: std::cell::OnceCell::new(),
            visit,
            deadlines,
            sampled: 0.,
            whose: Whose::Standing,
            bounded: false,
            left: 0,
            device_lost: false,
        };
        Ok(Self { measured })
    }

    pub(super) fn device_lost(&self) -> bool {
        self.measured.device_lost
    }

    pub(super) fn begin(&mut self, whose: Whose, left: usize) {
        self.measured.whose = whose;
        self.measured.left = left;
        self.measured.bounded = false;
    }

    pub(super) fn bounded(&mut self) {
        self.measured.bounded = true;
    }

    pub(super) fn store(&self) -> &'a dyn RecordStore<PointKey> {
        self.measured.records.store
    }

    /// Persist the opened device's already-calibrated [`seismic::DevicePhysics`]
    /// summary into `store` with zero duplicate kernel compilation or GPU sweep.
    pub(super) fn walk(
        &mut self,
        _part: CostWalk,
    ) -> (Option<ExecutorCostsError>, Vec<ExecutorCostsError>) {
        if self.measured.device_lost {
            return (None, Vec::new());
        }
        let physics = self.measured.device.device_physics();
        let points = physics_points(&self.measured.records.executor, physics);
        for (key, timing) in points {
            self.record(key, |_| Ok(Record::Measured(timing.into())));
            if self.measured.device_lost {
                break;
            }
        }
        (None, Vec::new())
    }

    pub(super) fn device(&self) -> &'d Device {
        self.measured.device
    }

    pub(super) fn charges(&self) -> &'d seismic::Charges {
        self.measured.charges
    }

    /// Take the point `key` by `make`, on the job's device, under the job's
    /// attempts and its time: a point no timing loop measures.
    pub(super) fn record(
        &mut self,
        key: PointKey,
        make: impl FnOnce(&seismic::Charges) -> Result<Record, String>,
    ) {
        if self.measured.device_lost {
            return;
        }
        let began = std::time::Instant::now();
        let _ = self.measured.next();
        let measured = &mut self.measured;
        let store = measured.records.store;
        match store.load(&key) {
            Ok(Some(existing)) => {
                return measured.tell(
                    key,
                    Outcome::<String, String>::Loaded(existing),
                    began,
                    None,
                );
            }
            Ok(None) => {}
            Err(error) => {
                return measured.tell(key, Outcome::<String, String>::Store(error), began, None);
            }
        }
        if measured.deadlines.remaining().is_zero() {
            return measured.tell(key, Outcome::<String, String>::Expired, began, None);
        }
        let (made, record) = match (measured.attempting)(&key) {
            Attempt::Skip(reason) => (None, Ok(Record::Unobtainable { reason })),
            Attempt::Proceed => (Some(std::time::Instant::now()), make(measured.charges)),
        };
        let stored = record.and_then(|record| {
            store
                .store(&key, &record)
                .map_err(|error| error.to_string())?;
            Ok(record)
        });
        let outcome = match stored {
            Ok(Record::Measured(timing)) => Outcome::Measured(timing),
            Ok(Record::Unobtainable { reason }) => Outcome::Skipped(reason),
            Err(reason) => Outcome::<String, String>::Failed(reason),
        };
        measured.tell(key, outcome, began, made);
    }

    pub(super) fn identity(&self) -> Identity {
        self.measured.records.executor.clone()
    }

    /// Time a convert point under `key`, consuming `form`'s kernel from the
    /// job's single `ProgramSet` worker-pool formation, its record kept in
    /// `store`. Returns whether the point was freshly measured.
    pub(super) fn time_convert_in<F>(
        &mut self,
        key: PointKey,
        form: &ConvertForm,
        store: &dyn RecordStore<PointKey>,
        build: F,
    ) -> bool
    where
        F: FnOnce(
            RecordTensors<&MeasurementKernel<repack_weight::Entry>>,
        ) -> Result<Point, ExecutorCostsError>,
    {
        if self.measured.device_lost {
            return false;
        }
        let began = std::time::Instant::now();
        let (how, ends) = self.measured.next();
        let measured = &mut self.measured;
        let device = measured.device;
        let program_set = &measured.program_set;
        let programs = &measured.programs;
        let host = &mut *measured.attempting;
        let (mut quiet, mut made) = (None, None);
        let mut outcomes = measured.measurer.measure_all(
            vec![(key, || {
                let formed = &programs.get_or_init(|| program_set.form(device)).programs;
                let kernel = formed
                    .converts
                    .iter()
                    .find(|(queued, _)| queued == form)
                    .expect("every ConvertForm measured in a job was queued in ProgramSet")
                    .1
                    .wait()
                    .as_ref()
                    .map_err(|error| Unformed::Never(error.clone()))?;
                let point = build(kernel.as_ref()).map_err(Unformed::Now)?;
                quiet = formed.quiet(true);
                made = Some(std::time::Instant::now());
                Ok(point)
            })],
            &how,
            seismic::measure::Deadline::new(Some(ends)),
            store,
            &mut |key| {
                programs.get_or_init(|| program_set.form(device));
                host(key)
            },
        );
        drop(quiet);
        let (key, outcome) = outcomes.pop().expect("one point is measured");
        let fresh = matches!(outcome, Outcome::Measured(_));
        self.measured.tell(key, outcome, began, made);
        fresh
    }

    pub(super) fn time<W, F>(&mut self, key: PointKey, host: bool, build: F)
    where
        W: seismic::measure::Work<Error = CallError, Clock = seismic::PhysicalIdentity>,
        F: FnOnce() -> Result<W, Unformed<ExecutorCostsError>>,
    {
        let store = self.measured.records.store;
        let _ = self.time_in(key, host, store, build);
    }

    pub(super) fn time_in<W, F>(
        &mut self,
        key: PointKey,
        host: bool,
        store: &dyn RecordStore<PointKey>,
        build: F,
    ) -> bool
    where
        W: seismic::measure::Work<Error = CallError, Clock = seismic::PhysicalIdentity>,
        F: FnOnce() -> Result<W, Unformed<ExecutorCostsError>>,
    {
        if self.measured.device_lost {
            return false;
        }
        let began = std::time::Instant::now();
        let (how, ends) = self.measured.next();
        let measured = &mut self.measured;
        let programs = &measured.programs;
        let (mut quiet, mut made) = (None, None);
        let mut outcomes = measured.measurer.measure_all(
            vec![(key, || {
                let point = build()?;
                quiet = Self::quiet(programs, host);
                made = Some(std::time::Instant::now());
                Ok(point)
            })],
            &how,
            seismic::measure::Deadline::new(Some(ends)),
            store,
            &mut *measured.attempting,
        );
        drop(quiet);
        let (key, outcome) = outcomes.pop().expect("one point is measured");
        let fresh = matches!(outcome, Outcome::Measured(_));
        self.measured.tell(key, outcome, began, made);
        fresh
    }

    fn quiet(programs: &std::cell::OnceCell<Formed>, host: bool) -> Option<Quiet> {
        programs.get().and_then(|formed| formed.programs.quiet(host))
    }

    pub(super) fn time_host<W, F>(&mut self, key: PointKey, build: F) -> bool
    where
        W: seismic::measure::Work<Error = String, Clock = ()>,
        F: FnOnce() -> Result<W, Unformed<ExecutorCostsError>>,
    {
        let store = self.measured.records.store;
        self.time_host_in(key, store, build)
    }

    pub(super) fn time_host_in<W, F>(
        &mut self,
        key: PointKey,
        store: &dyn RecordStore<PointKey>,
        build: F,
    ) -> bool
    where
        W: seismic::measure::Work<Error = String, Clock = ()>,
        F: FnOnce() -> Result<W, Unformed<ExecutorCostsError>>,
    {
        let began = std::time::Instant::now();
        let (how, ends) = self.measured.next();
        let measured = &mut self.measured;
        let programs = &measured.programs;
        let (mut quiet, mut made) = (None, None);
        let mut clocks = seismic::measure::HeldClocks::new(
            crate::MEASUREMENT_ERROR_RATE,
            crate::MIN_SAMPLE_SECONDS,
        );
        let mut outcomes = seismic::measure::measure_all(
            vec![(key, || {
                quiet = Self::quiet(programs, true);
                let work = build()?;
                made = Some(std::time::Instant::now());
                Ok(work)
            })],
            &how,
            seismic::measure::Deadline::new(Some(ends)),
            &mut clocks,
            store,
            &mut *measured.attempting,
        );
        drop(quiet);
        let (key, outcome) = outcomes.pop().expect("one point is measured");
        let fresh = matches!(outcome, Outcome::Measured(_));
        self.measured.tell(key, outcome, began, made);
        fresh
    }

    pub(super) fn held(self) -> Held {
        if let Some(formed) = self.measured.programs.get() {
            formed.programs.formation.close();
        }
        Held {
            _programs: self.measured.programs.into_inner(),
        }
    }
}

/// Retrace `executor`'s [`ExecutorCosts`] from stored `DevicePhysics` records
/// without opening a device or compiling any kernel.
pub(super) fn retraced(
    topology: &DeviceTopology,
    executor: &Executor,
    store: &dyn RecordStore<PointKey>,
) -> Result<StoredCosts, ExecutorCostsError> {
    let identity = executor_identity(topology, executor)?;
    let keys = physics_keys(&identity);
    let mut read = Vec::with_capacity(keys.len());
    let mut timings = Vec::with_capacity(keys.len());
    for key in keys {
        match store
            .load(&key)
            .map_err(|error| failed("a measurement record")(&error))?
        {
            Some(record) => {
                let timing = match &record {
                    Record::Measured(measured) => measured.timing,
                    Record::Unobtainable { reason } => {
                        return Err(ExecutorCostsError::new(reason.as_str().to_owned()));
                    }
                };
                timings.push(timing);
                read.push((key, record));
            }
            None => return Ok(StoredCosts::Missing(key)),
        }
    }
    let [dram_timing, matrix_timing, launch_timing, pipelined_timing, round_trip_timing] = [
        timings[0], timings[1], timings[2], timings[3], timings[4],
    ];
    let dram_rate = MeasuredCost::rate(PHYSICS_REF_BYTES, &dram_timing);
    let matrix_flops = MeasuredCost::rate(PHYSICS_REF_FLOPS, &matrix_timing);
    let launch_seconds = unscaled_cost(PHYSICS_REF_LAUNCHES, &launch_timing);
    let step_pipelined_seconds = unscaled_cost(PHYSICS_REF_PIPELINED_STEPS, &pipelined_timing);
    let step_round_trip_seconds = unscaled_cost(PHYSICS_REF_ROUND_TRIP_STEPS, &round_trip_timing);
    let costs = build_executor_costs(
        topology,
        executor,
        dram_rate,
        matrix_flops,
        launch_seconds,
        step_pipelined_seconds,
        step_round_trip_seconds,
    )?;
    Ok(StoredCosts::Complete {
        costs,
        records: read,
        pending: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::demand::layout_of;
    use seismic::measure::pricing::{Bytes, Flops, HistoryRead};
    use seismic::measure::Reason;

    /// A host route whose activation rate no record can give is named, and
    /// one merely unrecorded is not: the second is pending, the first never
    /// ends ([`ExecutorCosts::unobtainable_along`]).
    #[test]
    fn a_host_route_that_cannot_be_read_is_named() {
        let (device, link) = (
            super::super::synthetic::kind(0),
            super::super::synthetic::kind(1),
        );
        let mut costs = super::super::synthetic::costs();
        costs.placements.host = Placement {
            first: device,
            rest: vec![link],
        };
        costs.routes = vec![RouteCosts {
            route: link,
            activation: None,
            formats: Vec::new(),
        }];
        assert!(!costs.reads_along(Storage::Host));
        assert!(
            costs.unobtainable_along(Storage::Host).is_none(),
            "unrecorded is pending, not unobtainable"
        );
        costs.unobtainable = vec![Unobtainable {
            figure: Derived::ActivationRate(link),
            step: "probe".into(),
            cannot: Cannot::Point,
            reason: "recorded unobtainable".into(),
        }];
        let unread = costs
            .unobtainable_along(Storage::Host)
            .expect("the host route is named");
        assert_eq!(unread.figure, Derived::ActivationRate(link));
        assert!(unread.to_string().contains("recorded unobtainable"));
    }

    /// A point that touches the host holds the formation between its
    /// programs: none begins while it is held, and the hold waits for the one
    /// forming however long it takes.
    #[test]
    fn a_hold_keeps_the_formation_between_programs() {
        let programs = Programs {
            converts: Vec::new(),
            formation: Arc::default(),
            host: false,
        };
        let pause = std::time::Duration::from_millis(20);
        let compiling = programs
            .formation
            .begin()
            .expect("nothing holds the formation");
        let held = std::thread::scope(|scope| {
            let hold = scope.spawn(|| programs.quiet(true).is_some());
            std::thread::sleep(pause);
            assert!(!hold.is_finished(), "a hold waits for the program forming");
            drop(compiling);
            hold.join().unwrap()
        });
        assert!(held, "the program formed, the hold is taken");
        let quiet = programs
            .quiet(true)
            .expect("a point that touches the host holds the formation");
        let compiling = std::thread::scope(|scope| {
            let begun = scope.spawn(|| programs.formation.begin());
            std::thread::sleep(pause);
            assert!(!begun.is_finished(), "no program begins while held");
            drop(quiet);
            begun
                .join()
                .unwrap()
                .expect("the hold released, the program begins")
        });
        let pending = Pending::<Result<(), ExecutorCostsError>>::new();
        std::thread::scope(|scope| {
            let point = scope.spawn(|| pending.wait().is_err());
            std::thread::sleep(pause);
            assert!(!point.is_finished(), "a point waits for its kernel forming");
            pending.set(Err(ExecutorCostsError::new("no kernel")));
            drop(compiling);
            assert!(
                point.join().unwrap(),
                "a kernel that failed to form never makes its point"
            );
        });
        programs.formation.close();
        assert!(
            programs.formation.begin().is_none(),
            "no program begins once the walks are done"
        );
    }

    /// `PointRequest::Costs` reserves zero device backings and zero walk kernels
    /// now that the duplicate GPU sweep is retired into `DevicePhysics`, while
    /// `PointRequest::Convert` still reserves its exact conversion planes and peak.
    #[test]
    fn reserved_measurement_uses_exact_conversion_planes_and_zero_cost_walk_backings() {
        use crate::assessment::{Outstanding, PointRequest};
        let topology = seismic::fixtures::recorded::m4_pro();
        let executor = topology
            .executors()
            .iter()
            .find(|e| e.backend() == seismic::BackendName::Metal)
            .unwrap();
        let mut requests = Outstanding::default();
        let backings = |work: &Outstanding| ExecutorCosts::backings(&topology, executor, work).unwrap();
        assert_eq!(backings(&requests), (0, 0));
        let gated = ConvertForm::reference(executor.backend()).unwrap().unwrap();
        let mut plain = gated;
        plain.record.gate = None;
        let demand = |form: ConvertForm| {
            form.measure_demand(executor.limits().allocations().granularity)
                .unwrap()
                .device
        };
        requests.loads.push(PointRequest::Convert(plain));
        requests.loads.push(PointRequest::Convert(plain));
        assert_eq!(backings(&requests), (demand(plain), 2));
        requests.loads.push(PointRequest::Convert(gated));
        assert_eq!(backings(&requests), (demand(gated), 5));
        let required = Outstanding {
            standing: vec![PointRequest::Costs(CostWalk::Required)],
            loads: Vec::new(),
        };
        assert_eq!(backings(&required), (0, 0));
        requests.standing = required.standing;
        assert_eq!(backings(&requests), (demand(gated), 5));
        let whole = Outstanding {
            standing: vec![PointRequest::Costs(CostWalk::Whole)],
            loads: Vec::new(),
        };
        assert_eq!(backings(&whole), (0, 0));
    }

    #[test]
    fn a_depth_is_priced_on_its_ladder_segment() {
        let per_token = token_bytes(KvCodec::Dense).unwrap() as f64;
        let cost = |value| MeasuredCost {
            value,
            interval: None,
            samples: 8,
        };
        let at = |depth: f64| {
            let shallow = depth.min(16384.) * per_token / 100e9;
            let deep = (depth - 16384.).max(0.) * per_token / 200e9;
            10e-6 + shallow + deep
        };
        let [first, second, third] = HISTORY_DEPTHS[..3] else {
            unreachable!("the ladder has three rungs and more")
        };
        let history = HistoryCosts::new(
            KvCodec::Dense,
            vec![
                cost(at(first as f64)),
                cost(at(second as f64)),
                cost(at(third as f64)),
            ],
        )
        .unwrap();
        let price = |depth: f64| {
            let line = history.ladder().unwrap().line(depth);
            line.fixed_seconds + depth * per_token * line.seconds_per_byte
        };
        for depth in [4096., 12000., 16384., 24576., 65536.] {
            assert!((price(depth) / at(depth) - 1.).abs() < 1e-9, "{depth}");
        }
        assert!(
            (history.ladder().unwrap().line(65536.).seconds_per_byte * 200e9 - 1.).abs() < 1e-9
        );
    }

    #[test]
    fn a_rung_faster_than_one_below_it_prices_a_flat_segment() {
        let per_token = token_bytes(KvCodec::AffineK8V4).unwrap() as f64;
        let cost = |value| MeasuredCost {
            value,
            interval: None,
            samples: 8,
        };
        let history = HistoryCosts::new(
            KvCodec::AffineK8V4,
            vec![cost(2e-3), cost(1.5e-3), cost(4e-3)],
        )
        .unwrap();
        let flat = history.ladder().unwrap().line(12000.);
        assert_eq!(flat.seconds_per_byte, 0.);
        assert_eq!(flat.fixed_seconds, 2e-3);
        let rising = history.ladder().unwrap().line(24576.);
        let between = (HISTORY_DEPTHS[2] - HISTORY_DEPTHS[1]) as f64 * per_token;
        assert!((rising.seconds_per_byte * between / 2e-3 - 1.).abs() < 1e-12);
    }

    #[test]
    fn a_history_ladder_requires_two_measured_depths() {
        let one = HistoryCosts::new(
            KvCodec::Dense,
            vec![MeasuredCost {
                value: 2e-3,
                interval: None,
                samples: 8,
            }],
        )
        .unwrap();
        assert!(one.ladder().is_none());
        let none = HistoryCosts::new(KvCodec::Dense, Vec::new()).unwrap();
        assert!(none.ladder().is_none());
    }

    /// The composition ratio is the chain's time over its layers' calls as
    /// the costs price them alone, each a launch.
    #[test]
    fn the_composition_ratio_is_the_chain_over_its_calls_priced() {
        let costs = crate::assessment::fixtures::costs();
        let format = chain_element(seismic::BackendName::Cpu).unwrap();
        let features = HIDDEN;
        let depth = HISTORY_DEPTHS[0] as f64;
        let launch = 5e-6;
        let call = |bytes: f64, rate: f64, flops: f64| (bytes / rate).max(flops / 20e12) + launch;
        let gate_up = 2 * format.canonical_byte_len(&[features, HIDDEN]).unwrap();
        let output = format.canonical_byte_len(&[HIDDEN, features]).unwrap();
        let history = depth * token_bytes(KvCodec::Dense).unwrap() as f64;
        let flops = (features * HIDDEN) as f64;
        let layer = call(gate_up as f64, 300e9, 4. * flops)
            + call(history, 200e9, depth * (2 * KV_HEADS * 4 * 2 * HEAD_WIDTH) as f64)
            + 10e-6
            + call(output as f64, 300e9, 2. * flops)
            + launch;
        let layers = 6;
        let calls = vec![
            Work {
                weights: vec![Bytes {
                    format: format_of(format),
                    bytes: gate_up,
                }],
                row_flops: vec![Flops {
                    format: format_of(format),
                    flops: 4 * features * HIDDEN,
                }],
                ..Work::default()
            },
            Work {
                history: Some(HistoryRead::dense(
                    layout_of(KvCodec::Dense),
                    token_bytes(KvCodec::Dense).unwrap(),
                    2 * KV_HEADS * 4 * (2 * HEAD_WIDTH),
                    None,
                )),
                ..Work::default()
            },
            Work {
                weights: vec![Bytes {
                    format: format_of(format),
                    bytes: output,
                }],
                row_flops: vec![Flops {
                    format: format_of(format),
                    flops: 2 * features * HIDDEN,
                }],
                ..Work::default()
            },
            Work::default(),
        ];
        let costs = ExecutorCosts {
            chain: ChainCost {
                timing: Timing {
                    median: 1.25 * layers as f64 * layer,
                    interval: None,
                    samples: 8,
                },
                layers,
                calls,
            },
            ..costs
        };
        let ratio = costs.composition().unwrap();
        assert!((ratio.value / 1.25 - 1.).abs() < 1e-12, "{}", ratio.value);
    }

    /// Records held in memory.
    #[derive(Default)]
    struct HeldStore(std::cell::RefCell<Vec<(PointKey, Record)>>);

    impl RecordStore<PointKey> for HeldStore {
        fn load(&self, key: &PointKey) -> Result<Option<Record>, seismic::measure::StoreError> {
            Ok(self
                .0
                .borrow()
                .iter()
                .find(|(held, _)| held == key)
                .map(|(_, record)| record.clone()))
        }

        fn store(
            &self,
            key: &PointKey,
            record: &Record,
        ) -> Result<(), seismic::measure::StoreError> {
            self.0.borrow_mut().push((key.clone(), record.clone()));
            Ok(())
        }
    }

    /// Stored `ExecutorCosts` complete with the 5 `DevicePhysics` records,
    /// leaving zero pending points and zero derived/unmeasured figures.
    #[test]
    fn stored_costs_complete_with_device_physics_records() {
        let catalog = seismic::Devices::discover(&[]).unwrap();
        let topology = catalog.topology();
        let executor = topology
            .executors()
            .iter()
            .find(|executor| executor.backend() == seismic::BackendName::Cpu)
            .unwrap()
            .clone();
        let measured = Record::Measured(
            Timing {
                median: 1e-3,
                interval: None,
                samples: 8,
            }
            .into(),
        );
        let stored = HeldStore::default();
        let mut missing = Vec::new();
        let (costs, records, pending) = loop {
            match ExecutorCosts::stored(&topology, &executor, &stored).unwrap() {
                StoredCosts::Missing(key) => {
                    assert!(
                        missing.len() < PHYSICS_POINTS,
                        "a physics point is missing again: {key:?}"
                    );
                    stored.store(&key, &measured).unwrap();
                    missing.push(key);
                }
                StoredCosts::Complete {
                    costs,
                    records,
                    pending,
                } => break (costs, records, pending),
            }
        };
        assert_eq!(missing.len(), PHYSICS_POINTS, "{missing:?}");
        assert!(!pending, "physics-backed costs leave no pending whole-walk points");
        assert_eq!(records.len(), PHYSICS_POINTS);
        assert!(costs.derived(seismic::BackendName::Cpu).is_empty());
        assert!(costs.matrix_flops(Element::bf16()).is_some());
        assert!(costs.dense.ladder().is_some());
        assert!(costs.affine.ladder().is_some());
        assert!((costs.composition().unwrap().value - 1.0).abs() < 1e-12);

        let unobtainable = HeldStore::default();
        unobtainable
            .store(
                &missing[0],
                &Record::Unobtainable {
                    reason: Reason::new("device physics unavailable"),
                },
            )
            .unwrap();
        assert!(ExecutorCosts::stored(&topology, &executor, &unobtainable).is_err());
    }

    /// `ExecutorCosts::from_physics` and `physics_points` -> `ExecutorCosts::stored`
    /// agree exactly on DRAM bandwidth, matrix FLOPs, launch overhead, history
    /// ladders, and zero derived figures.
    #[test]
    fn from_physics_and_stored_records_round_trip_identically() {
        let topology = seismic::fixtures::recorded::m4_pro();
        let executor = topology
            .executors()
            .iter()
            .find(|e| e.backend() == seismic::BackendName::Metal)
            .unwrap();
        let spec = seismic::step::assessment::device_spec_from_topology(executor);
        let physics = seismic::DevicePhysics::test_fixture(&spec, |_| Ok(1.0))
            .expect("valid calibrated DevicePhysics fixture");

        let direct = ExecutorCosts::from_physics(&topology, executor, &physics).unwrap();
        assert!(direct.derived(executor.backend()).is_empty());
        assert!(direct.dense.ladder().is_some());
        assert!(direct.affine.ladder().is_some());
        assert!((direct.composition().unwrap().value - 1.0).abs() < 1e-12);
        assert!(matches!(
            direct.host_reads(),
            super::super::Priced::Measured(magnitude_cost_model::HostReads::Unified)
        ));

        let identity = executor_identity(&topology, executor).unwrap();
        let store = HeldStore::default();
        for (key, timing) in physics_points(&identity, &physics) {
            store
                .store(&key, &Record::Measured(timing.into()))
                .unwrap();
        }
        let StoredCosts::Complete {
            costs: reloaded,
            records,
            pending,
        } = ExecutorCosts::stored(&topology, executor, &store).unwrap()
        else {
            panic!("stored physics records must complete ExecutorCosts");
        };
        assert!(!pending);
        assert_eq!(records.len(), PHYSICS_POINTS);
        assert!(
            (reloaded.first.activation.bytes_per_second.value
                / direct.first.activation.bytes_per_second.value
                - 1.0)
                .abs()
                < 1e-12
        );
        assert!(
            (reloaded.matrix_flops(Element::bf16()).unwrap()
                / direct.matrix_flops(Element::bf16()).unwrap()
                - 1.0)
                .abs()
                < 1e-12
        );
        assert!((reloaded.launch() / direct.launch() - 1.0).abs() < 1e-12);
        assert!(
            (reloaded.step_pipelined_seconds.value - direct.step_pipelined_seconds.value).abs()
                <= 1e-12 * direct.step_pipelined_seconds.value.max(1.0)
        );
        assert!(
            (reloaded.step_round_trip_seconds.value - direct.step_round_trip_seconds.value).abs()
                <= 1e-12 * direct.step_round_trip_seconds.value.max(1.0)
        );
    }

    #[test]
    fn every_stored_history_layout_is_measured() {
        for name in ["dense", "affine-k8v4", "rotated-k4v4"] {
            let codec: KvCodec = name.parse().unwrap();
            let read = codec.spec(DType::BF16, 64, 64).encoding() != HistoryEncoding::Unsupported;
            assert_eq!(HISTORY_LAYOUTS.contains(&codec), read, "{name}");
        }
    }

    #[test]
    fn a_rotation_takes_at_least_two_sets() {
        assert_eq!(rotation_sets(32 << 20, 134 << 20), 2);
        assert_eq!(rotation_sets(32 << 20, 64 << 20), 2);
        assert_eq!(rotation_sets(32 << 20, 1 << 20), 128);
        assert_eq!(rotation_sets(UNREPORTED_CACHE, 75 << 20), 14);
    }

    #[test]
    fn measured_formats_hold_every_resident_element_once() {
        for backend in seismic::BackendName::ALL {
            let formats = measured_formats(backend);
            let layout = resident_layout(ExecutionPath::Native, backend);
            for dense in [DType::BF16, DType::F16, DType::F32] {
                for encoding in Encoding::ALL {
                    for activations in [ScaledActivations::Rounded, ScaledActivations::Nvfp4] {
                        for width in [HIDDEN, HIDDEN + 32] {
                            if let Some(element) =
                                resident_element(encoding, activations, width, dense, layout)
                            {
                                assert!(formats.contains(&element), "{backend:?} {element:?}");
                            }
                        }
                    }
                }
            }
            assert!(formats.contains(&Element::bf16()), "{backend:?}");
            assert!(
                formats.contains(&chain_element(backend).unwrap()),
                "{backend:?}"
            );
            for (at, format) in formats.iter().enumerate() {
                assert!(!formats[..at].contains(format), "{backend:?} {format:?}");
            }
        }
    }

    #[test]
    fn measured_formats_include_packed_operands_on_each_backend() {
        let vulkan = measured_formats(seismic::BackendName::Vulkan);
        let a4f_rows16 = Element::named("nvfp4g16a4f@rows16").unwrap();
        let a8_rows16 = Element::named("mxfp8g32a8@rows16").unwrap();
        assert!(vulkan.contains(&a4f_rows16));
        assert!(vulkan.contains(&a8_rows16));
        assert!(vulkan.contains(&Element::named("nvfp4g16a4@rows16").unwrap()));
        for (backend, suffix) in [
            (seismic::BackendName::Cpu, "rows16"),
            (seismic::BackendName::Metal, "rows16"),
            (seismic::BackendName::Cuda, "mma16"),
            (seismic::BackendName::Vulkan, "rows16"),
        ] {
            let formats = measured_formats(backend);
            assert!(
                formats.iter().any(|e| e.name().starts_with("nvfp4g16a4f@")),
                "{backend:?} ({suffix}) must measure nvfp4g16a4f"
            );
            assert!(
                formats.iter().any(|e| e.name().starts_with("mxfp8g32a8@")),
                "{backend:?} ({suffix}) must measure mxfp8g32a8"
            );
        }
    }

    /// Issue #400: Ergo's dense and routed entries must be admissible on Vulkan
    /// for recipes 2 (`nvfp4g16a4f@rows16`) and 3 (`mxfp8g32a8@rows16`).
    #[test]
    fn vulkan_admits_ergo_operand_recipes_in_assessment_domain() {
        use magnitude_kernels::entries::{
            attention_output, attention_project, dense_expand, dense_up, routed_down,
            routed_experts_up, routed_up,
        };

        let target = seismic::step::assessment::InspectionTarget::Vulkan(None).spec();
        for weight_name in ["nvfp4g16a4f@rows16", "mxfp8g32a8@rows16"] {
            let w = Element::named(weight_name).unwrap();
            let a = Element::bf16();
            let scale = weight_name.starts_with("nvfp4");
            let precision = seismic::PrecisionContract::default;
            let inputs = [
                crate::KernelSpecialization::of::<dense_expand::Entry>(
                    &dense_expand::Spec {
                        act: dense_expand::GluActivation::Silu,
                        glu_limit: None,
                        gate_cap: None,
                        up_cap: None,
                        a,
                        nw: Element::f32(),
                        gw: w,
                        uw: w,
                        has_norm: true,
                        has_gate_scale: false,
                        has_up_scale: false,
                        has_gate_bound: false,
                        has_up_bound: false,
                        precision: precision(),
                    },
                    RowRegime::Decode,
                ),
                crate::KernelSpecialization::of::<dense_output::Entry>(
                    &dense_output::Spec {
                        a,
                        dw: w,
                        has_inject: false,
                        has_down_scale: false,
                        has_down_bound: false,
                        precision: precision(),
                    },
                    RowRegime::Decode,
                ),
                crate::KernelSpecialization::of::<dense_up::Entry>(
                    &dense_up::Spec {
                        act: dense_up::UnaryActivation::Silu,
                        a,
                        nw: Element::f32(),
                        uw: w,
                        has_norm: true,
                        has_up_scale: scale,
                        precision: precision(),
                    },
                    RowRegime::Decode,
                ),
                crate::KernelSpecialization::of::<attention_project::Entry>(
                    &attention_project::Spec {
                        mode: attention_project::ProjectMode::Full,
                        a,
                        nw: Element::f32(),
                        y: a,
                        iy: a,
                        qw: w,
                        gw: w,
                        kw: w,
                        vw: w,
                        iqw: w,
                        ikw: w,
                        has_input_norm: true,
                        has_query_weight: true,
                        has_gate_weight: false,
                        has_key_weight: true,
                        has_value_weight: true,
                        has_indexer_query_weight: false,
                        has_indexer_key_weight: false,
                        has_query_scale: scale,
                        has_gate_scale: false,
                        has_key_scale: scale,
                        has_value_scale: scale,
                        has_query_bound: false,
                        has_gate_bound: false,
                        has_key_bound: false,
                        has_value_bound: false,
                        has_query_out: true,
                        has_gate_out: false,
                        has_key_out: true,
                        has_value_out: true,
                        has_indexer_query_out: false,
                        has_indexer_key_out: false,
                        precision: precision(),
                    },
                    RowRegime::Decode,
                ),
                crate::KernelSpecialization::of::<attention_output::Entry>(
                    &attention_output::Spec {
                        unrounded: false,
                        a,
                        ow: w,
                        has_output_scale: scale,
                        has_output_bound: false,
                        precision: precision(),
                    },
                    RowRegime::Decode,
                ),
                crate::KernelSpecialization::of::<routed_up::Entry>(
                    &routed_up::Spec {
                        act: routed_up::UpActivation::Silu,
                        a,
                        euw: w,
                        has_tier_up: false,
                        has_up_scale: scale,
                        precision: precision(),
                    },
                    RowRegime::Decode,
                ),
                crate::KernelSpecialization::of::<routed_down::Entry>(
                    &routed_down::Spec {
                        a,
                        r: Element::f32(),
                        edw: w,
                        has_tier_down: false,
                        precision: precision(),
                    },
                    RowRegime::Decode,
                ),
                crate::KernelSpecialization::of::<routed_experts_up::Entry>(
                    &routed_experts_up::Spec {
                        act: routed_experts_up::UpActivation::Silu,
                        use_rht: true,
                        a,
                        euw: w,
                        edw: w,
                        has_records_up: false,
                        has_records_down: false,
                        has_up_scale: scale,
                        precision: precision(),
                    },
                    RowRegime::Decode,
                ),
            ];
            for program in inputs {
                program.inspect(&target, |_| Ok(())).unwrap_or_else(|e| {
                    panic!(
                        "Vulkan {} {weight_name} failed to emit: {e}",
                        program.entry()
                    )
                });
            }
        }
    }

    #[test]
    fn missing_format_measurements_stay_unpriced() {
        let mut costs = crate::assessment::fixtures::costs();
        let format = Element::f32();
        let named = format_of(format);
        let activation = costs.first.activation.clone();
        costs.first.formats = vec![(
            format,
            FormatRates {
                pilot: activation.clone(),
                streamed: None,
            },
        )];
        costs.matrices.clear();
        assert_eq!(costs.matrix_flops(format), None);
        assert_eq!(costs.weight_rate(Storage::Device, format), None);
        let rates = costs.rates(&[named], &[]);
        assert_eq!(
            rates.require_matrix_rate(named),
            Err(PriceError::MatrixRate(named))
        );
        assert_eq!(
            rates.require_weight_rate(Storage::Device, named),
            Err(PriceError::WeightRate {
                storage: Storage::Device,
                format: named
            })
        );
        assert!(rates
            .require_weight_rate(Storage::Device, rates.activation)
            .is_ok());
        costs.first.formats[0].1.streamed = Some(activation);
        let matrix = costs.activation_matrix.clone().unwrap();
        let expected = matrix.flops.value;
        costs.matrices.push((format, matrix));
        assert_eq!(costs.matrix_flops(format), Some(expected));
        assert!(costs.weight_rate(Storage::Device, format).is_some());
    }

    #[test]
    fn compiling_and_quiet_guards_release_on_unwind() {
        let compiles = Arc::new(Compiles::default());
        let pause = std::time::Duration::from_millis(20);

        let panicked = std::thread::scope(|scope| {
            let compiles_worker = Arc::clone(&compiles);
            let compiling = compiles_worker.begin().expect("compile begins");
            let hold = scope.spawn(|| {
                let _quiet = compiles.hold();
            });
            std::thread::sleep(pause);
            assert!(!hold.is_finished(), "hold waits while compile is active");
            let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                let _guard = compiling;
                panic!("worker boom");
            }))
            .is_err();
            hold.join().unwrap();
            unwound
        });
        assert!(panicked);
        assert_eq!(compiles.state().compiling, 0);
        assert_eq!(compiles.state().held, 0);

        let active = compiles.begin().expect("compile begins");
        let panic = seismic::threads::Submitter::here()
            .run::<()>(|| panic!("formation panic"))
            .unwrap_err();
        let held_unwound = std::thread::scope(|scope| {
            let holder = scope.spawn(|| {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _quiet = compiles.hold();
                }))
                .is_err()
            });
            std::thread::sleep(pause);
            assert!(!holder.is_finished(), "hold waits while a compile runs");
            compiles.abandon(&panic);
            holder.join().unwrap()
        });
        assert!(held_unwound, "hold resumed the abandoned panic");
        assert_eq!(
            compiles.state().held,
            0,
            "Quiet guard released held on unwind"
        );
        drop(active);
        assert_eq!(compiles.state().compiling, 0);
    }

    /// Issue #539: on a Windows 11 Ryzen 5 7530U integrated Radeon with a
    /// 256 MiB BIOS `DEVICE_LOCAL` carve-out (`heap[0]`) and 7.45 GiB shared
    /// heap (`heap[1]`), `Route::all` picks the 7.45 GiB shared kind (id 1)
    /// for `Storage::Device`, while large-carve-out APUs retain DL kind 0.
    #[test]
    fn ryzen_7530u_routes_device_measurements_to_shared_heap_and_preserves_large_carveout_igpus() {
        let ryzen = seismic::fixtures::recorded::ryzen_7530u_windows();
        let ryzen_gpu = seismic::PhysicalIdentity::Uuid(seismic::fixtures::uuid(
            seismic::fixtures::RYZEN_7530U_WINDOWS_UUID,
        ));
        let ryzen_vk = seismic::fixtures::executor(&ryzen, seismic::BackendName::Vulkan, &ryzen_gpu);
        let (routes, placements) = Route::all(&ryzen, ryzen_vk).unwrap();
        assert_eq!(routes.device.route.id, 1);
        assert_eq!(placements.device.first.id, 1);
        assert_eq!(placements.upload.first.id, 1);
        assert_eq!(placements.host.first.id, 2);
        assert_eq!(
            routes.device.capacity,
            seismic::fixtures::RYZEN_7530U_WINDOWS_HEAPS[1]
        );
        assert_eq!(routes.others.len(), 1);
        assert_eq!(routes.others[0].route.id, 2);

        let r780 = seismic::fixtures::recorded::radeon_780m_windows();
        let r780_gpu = seismic::PhysicalIdentity::Uuid(seismic::fixtures::uuid(
            seismic::fixtures::RADEON_780M_WINDOWS_UUID,
        ));
        let r780_vk = seismic::fixtures::executor(&r780, seismic::BackendName::Vulkan, &r780_gpu);
        let (r780_routes, _) = Route::all(&r780, r780_vk).unwrap();
        assert_eq!(r780_routes.device.route.id, 0);
        assert_eq!(
            r780_routes.device.capacity,
            seismic::fixtures::RADEON_780M_WINDOWS_HEAPS[0]
        );

        let lnl = seismic::fixtures::recorded::lunar_lake_windows();
        let lnl_gpu = seismic::PhysicalIdentity::Uuid(seismic::fixtures::uuid(
            seismic::fixtures::LUNAR_LAKE_UUID,
        ));
        let lnl_vk = seismic::fixtures::executor(&lnl, seismic::BackendName::Vulkan, &lnl_gpu);
        let (lnl_routes, _) = Route::all(&lnl, lnl_vk).unwrap();
        assert_eq!(
            lnl_routes.device.capacity,
            seismic::fixtures::LUNAR_LAKE_WINDOWS_HEAP
        );
    }
}
