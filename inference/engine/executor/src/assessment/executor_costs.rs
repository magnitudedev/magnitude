//! What the engine's own kernels achieve on an executor (spec §2.14): for
//! each weight format a load can hold resident, the weight bytes its decode
//! projection streams per second along each allocation route of its
//! placements and the FLOPs per second of its projection over many rows; what its
//! decode attention costs per call and per history byte over each history
//! layout, how much slower its calls run composed in a step than alone,
//! what a launch costs inside a sealed graph, and what a step costs on the
//! host beyond its device time.
//!
//! The costs are made of measured points (spec §2.6): a kernel's calls, or a
//! sealed chain of them. One deterministic walk ([`walk`]) names them, in
//! order, and derives the costs from their timings: the measurement job
//! measures it as its requests ask ([`Walks`]), loading each point's record or
//! timing and storing it, and every start retraces it from the records alone
//! ([`ExecutorCosts::stored`]), so what a start derives from is exactly what
//! the job measured. The costs themselves are never stored.
//!
//! Every kernel is formed at its declaration's default specialization (the
//! fallback every load runs until tuning confirms something faster, so what
//! loads run is at least as fast) at the backend's resident layout, bf16
//! activations and H = 4096; the attention geometry is the catalog's
//! H = 4096 model's (Qwen3.5-9B: 4 key/value heads of 4 query heads, 256
//! wide, 64 of them rotated). Weights and activations are zeros: the
//! kernels' time does not depend on their values, and zeros hold no
//! subnormal a CPU would slow on.
//!
//! The kernels are few, and each is formed once per job ([`Programs`]): two
//! `dense_expand` programs per format at H = 4096 and the executor's F
//! ([`Sizes`]), one held to the decode projection's one row and one to the
//! matrix throughput's rows ([`Rows`]: each forms only the launches its
//! rows select), one `dense_output` at the
//! composition chain's shape, the decode attention over each history
//! layout, and `conditioning_overlay`. Every route, size and depth reuses
//! them. Forming a kernel is a compile (0.9 s on an M4 Pro's Metal, 1.5 to
//! 2.9 s through NVRTC on an RTX 3090 and a GB10, each about 0.01 s from
//! the kernel cache), so the job forms them all in parallel on the host's
//! threads, through the kernel cache, from when the first point no record
//! holds is reached, in the order the walk reads them, while the walk goes
//! on: each point waits only for its own kernels. The points are timed one
//! after another on the device, which a compile does not share; those that
//! touch the host (a route of host storage, the launch graph's host times,
//! and every point of an executor whose device is the host's CPU) are timed
//! only once every compile has ended.
//!
//! The costs need the probe, the activation dtype's rate along device
//! storage's first route, the walk's first, and the figures no other prices
//! ([`Required`]: the launch graph's times and the composition chain). Every
//! other figure is held where its point was read and priced from those that
//! were until then ([`ExecutorCosts`]), so the costs exist, and price every
//! model, once those are stored; until then they are pending. The walk's
//! steps after it are one plan ([`plan`]), each figure before those whose
//! prices without it are less far off, so what a job leaves unread is what
//! is priced closest until a later job reads it.
//!
//! Assessment's points (the standing requests',
//! [`super::requests::standing`]) share [`MEASUREMENT_SECONDS`] of sampling,
//! whatever the machine: a budget that sets how many samples each takes,
//! never whether it is read ([`Measured::within`]). Each samples for its
//! part of the budget left beside what the standing points after it are
//! forecast to sample at least, or until its median is resolved, and passes
//! what it does not take on; a part spent leaves a point one sample.
//! Whether a point is read is the job's time alone, its host's slot from
//! its device's opening: a point reached before it ends is begun, its
//! kernels formed however long they take, and timed to its end, and one
//! reached after is left unrecorded, the next job resuming from the records
//! stored ([`Measured::ends`]). So a busy host takes samples from a figure,
//! or moves it to a later job, and never decides what is recorded of it.
//!
//! A history layout's costs are read on a ladder of depths
//! ([`HISTORY_DEPTHS`], the depths estimates read), as far as a rung fits
//! its storage and its call a point's share of the job, each rung's calls
//! rotating from memory where memory can move them ([`UNROTATED`]), in at
//! most an eighth of its storage; an estimate prices a depth on the segment
//! of the ladder it lies in. The composition chain's layers read their
//! weights and history from memory as a model's do, and its ratio is its
//! time over its calls' as the other figures price them
//! ([`ChainRead::composition`]), so it scales a step's price to its time. A
//! streaming kernel's figure is timed with its calls rotating through as
//! many argument sets as span four times the largest cache that can serve
//! them ([`CACHE_MULTIPLE`]), so the bytes come from memory: a projection's
//! sets hold megabytes to tens of megabytes each, and a history rung's
//! thirty-two megabytes or more, so a rotation's sets stay few (Metal
//! refuses a rotation of hundreds of thousands of views to its residency
//! set). Every rotated operand of every point is a view of one
//! zero-filled backing per route ([`Backings`]), allocated once a job, so a
//! point's making allocates and fills none of its rotation; the history
//! rows a point appends are zeroed again once it is timed.
//!
//! A point that fails, or that the job records unobtainable, leaves its
//! figure priced from those read; a required one that does means the
//! executor has no costs.

use super::demand::{element_of, format_of, layout_of};
use super::streaming_costs::ConvertForm;
use magnitude_cost_model::Census;
use seismic::measure::pricing::{self, Bytes, DecodeLine, Figures, Flops, Format, HistoryFigure, HistoryLadder, HistoryRead, Layout, PriceError, Rates, Storage, Work};
use super::requests::JobDeadlines;
use super::AssessmentError;
use crate::{resident_element, resident_elements, resident_layout, ExecutionPath};
use magnitude_artifacts::gguf::Encoding;
use magnitude_batching::{ClassLimits, Demand, PackedRowTables, Row, RowHistory, Slot};
use magnitude_family_contracts::{GluLimit, Rotary, ScaledActivations};
use magnitude_kernels::{
    attention_decode, attention_decode_k8v4, conditioning_overlay, dense_expand, dense_output,
    routed_land,
};
use magnitude_state::{HistoryEncoding, KvCodec};
use seismic::measure::{Attempt, Measure, Outcome, Reason, Record, RecordStore, Timing, Unformed};
use seismic::{
    AccessPathId, BoundEntry, CallError, DType, Device, DeviceTopology, Element,
    Entry, Executor, GraphTiming, Identity, KernelIdentity, Measurer, NativeKernel,
    NativeKind, NativeSpecialization, Point, PointKey, SlabLayout, SlabRegion,
    SlabTensor, Tensor,
};
use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

/// The format the composition chain's projections are resident in: the
/// reference model's (Qwen3.5-9B at Q4).
const CHAIN_FORMAT: Encoding = Encoding::Q4K;

/// How large the walk's projections are on an executor: the F of every
/// `dense_expand` program, where the executor's largest allocation holds a
/// weight of it (else the largest power of two below that does), and the
/// rows of the matrix throughput's.
///
/// On a GPU, F is 16384: at one row a call reads two Q4_K weights of 16384
/// × 4096 (75 MB), 128 µs at the 588 GB/s an RTX 3090 streams and 321 µs at
/// an M4 Pro's 235 GB/s, against their launch costs of 1.06 and 1.53 µs, so
/// launching is under 1% of the call (0.8% and 0.5%). Its arithmetic reaches
/// its throughput only over many rows, which reuse each weight: 512, the
/// prefill chunk loads run (`programs::invocation_demand`, the largest
/// tuning row class within the standard service's 512 launch rows).
///
/// The CPU's kernels are arithmetic where a GPU's stream: on a 4-vCPU EPYC
/// 7763 (2026-10-21) a 512-row call of the default specialization took
/// about 512 one-row calls (Q4G32S 33 s), 4 to 52 s each, so the 17 formats'
/// throughputs took most of an hour. Its throughput is reached at the 8
/// rows a decode step is priced at most (every format within 5% of its 512
/// × 16384 figure), and F 4096, the reference H, is as far from its 46 ns
/// launch: a one-row call reads 19 MB, at least 2.4 ms. Every projection
/// point is then a quarter as long, and a throughput's a 256th.
/// Vulkan integrated GPUs (e.g., Intel UHD/Iris/Arc iGPUs and AMD APUs)
/// share a render engine with the desktop compositor under strict kernel
/// preemption/TDR limits (Linux `i915` 640 ms `preempt_timeout_ms`, Windows
/// WDDM 2 s TDR). A discrete-sized `16384 × 512` `dense_expand` dispatch
/// performs 137.44 GFLOPs (1–3+ s on a 24-EU UHD 730), triggering GPU hangs
/// and `VK_ERROR_DEVICE_LOST`. Sizing Vulkan `IntegratedGpu` to `F = 4096`
/// and `matrix_rows = 64` reduces a dispatch to 4.29 GFLOPs (~10–40 ms on
/// low-EU iGPUs) while still saturating GPU GEMM tiles and preserving
/// `rows > VERIFY_ROWS` for `PromptProcessing`. Apple Metal `IntegratedGpu`
/// (unified Apple Silicon) and discrete GPUs retain `(16384, 512)`.
const VULKAN_IGPU_MATRIX_ROWS: u64 = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Sizes {
    features: u64,
    matrix_rows: u64,
}

impl Sizes {
    /// The sizes of `executor`'s points: deterministic from static backend and
    /// executor kind so `Retraced` and `Measured` always agree on `PointKey`s.
    fn of(executor: &Executor) -> Self {
        Self::for_kind(executor.backend(), executor.kind())
    }

    fn for_kind(backend: seismic::BackendName, kind: seismic::ExecutorKind) -> Self {
        match (backend, kind) {
            (seismic::BackendName::Cpu, _) => Self {
                features: HIDDEN,
                matrix_rows: magnitude_kernels::constants::VERIFY_ROWS,
            },
            (seismic::BackendName::Vulkan, seismic::ExecutorKind::IntegratedGpu) => Self {
                features: HIDDEN,
                matrix_rows: VULKAN_IGPU_MATRIX_ROWS,
            },
            _ => Self {
                features: 16384,
                matrix_rows: 512,
            },
        }
    }
}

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

/// The measured formats: every element a load on `backend` holds weights
/// resident as ([`resident_elements`]) that `backend`'s `dense_expand`
/// contract does not unconditionally refute (e.g., operand recipes that a
/// backend has no native projection for), so the job's points are fixed for
/// the executor and every model's speed is arithmetic over them. The
/// activation dtype's (bf16, which also prices the bytes no weight format
/// holds: rows, state and uploads) and the chain's ([`CHAIN_FORMAT`]) are
/// among them.
fn measured_formats(backend: seismic::BackendName) -> &'static [Element] {
    static CPU: std::sync::OnceLock<Vec<Element>> = std::sync::OnceLock::new();
    static METAL: std::sync::OnceLock<Vec<Element>> = std::sync::OnceLock::new();
    static CUDA: std::sync::OnceLock<Vec<Element>> = std::sync::OnceLock::new();
    static VULKAN: std::sync::OnceLock<Vec<Element>> = std::sync::OnceLock::new();
    let slot = match backend {
        seismic::BackendName::Cpu => &CPU,
        seismic::BackendName::Metal => &METAL,
        seismic::BackendName::Cuda => &CUDA,
        seismic::BackendName::Vulkan => &VULKAN,
    };
    slot.get_or_init(|| {
        // Pin `dense_expand`'s bundle for the whole scan so all ~40–50 resident
        // formats share one decode instead of re-decoding the ~120 MB bundle per
        // format when called outside a `PlanningSession`.
        let _planning = seismic::PlanningSession::begin();
        resident_elements(resident_layout(ExecutionPath::Native, backend))
            .into_iter()
            .filter(|&format| {
                seismic::generated::native_implementation_at::<dense_expand::Entry>(
                    backend,
                    &[
                        ("NW", Element::f32()),
                        ("GW", format),
                        ("UW", format),
                        ("A", Element::bf16()),
                    ],
                )
                .expect("dense_expand checked module resolves")
                .is_some_and(|implementation| {
                    implementation
                        .constraint
                        .as_ref()
                        .and_then(|constraint| constraint.decided(&|_| None, &|_| None))
                        != Some(false)
                })
            })
            .collect()
    })
    .as_slice()
}

/// The history layouts whose decode attention is measured: every codec
/// whose history a native attention entry reads (`HistoryEncoding::Dense`
/// and `Affine`); rotated K4/V4 has none, so no load stores it.
pub const HISTORY_LAYOUTS: [KvCodec; 2] = [KvCodec::Dense, KvCodec::AffineK8V4];

/// The hidden width of every reference kernel: the catalog's H = 4096
/// model's (Qwen3.5-9B).
const HIDDEN: u64 = 4096;

/// The calls of the launch graph, and the most of the composition chain:
/// the regime a step is priced in (a decode step makes 100 to 300 calls).
const GRAPH_CALLS: usize = 256;

/// The width of the launch graph's rows: 64 F32 values, one call's least
/// work.
const GRAPH_WIDTH: u64 = 64;

/// The calls of one layer of the composition chain: the gate/up
/// projection, the attention over its first query-wide rows, the down
/// projection onto the residual, and the copy of the residual a row op
/// makes.
const CHAIN_LAYER_CALLS: usize = 4;

/// The seconds of sampling assessment's standing points
/// ([`super::requests::standing`]) share, whatever the machine and however
/// many points it has: a budget, not a bar. Only sampling takes it, each
/// point's from its work made to its end ([`Measured::sampled`]): neither
/// discovering, probing or opening the device, nor making a point or
/// forming its kernels, nor whatever the host did before it. They divide
/// it in their order, each sampling for its part of what is left beside the
/// fewest passes of those after it where forecast ([`Measured::within`]),
/// or until its median is resolved. A slower machine takes fewer samples
/// of each point and a faster one ends sooner; a busier host stretches each
/// sample, so fewer are read and fewer points begin in its job, but none
/// begun expires and none is priced for want of time. Whether a point is
/// begun is the job's time alone ([`super::requests::JobDeadlines::ends`]).
pub const MEASUREMENT_SECONDS: f64 = 10.0;

/// The fewest samples any persisted assessment point takes before its budget
/// may stop sampling, so a stored median never collapses to a single noisy
/// sample. Critical scaling baselines and multi-point line endpoints further
/// require [`seismic::measure::Stop::Bounded`].
const MIN_MEDIAN_SAMPLES: usize = 3;

/// The depths a history layout's ladder is read at, in tokens, as far as
/// its rungs fit ([`Walk::rung`]): from below the shortest context a model
/// serves to 256K, doubling. Estimates read 8K to 1M tokens (25K, 50K and
/// 75K, and each model's context); past the last rung measured, the
/// deepest segment prices them. A straight line through two depths does
/// not run through calls at the others: a history call's time per token
/// falls with depth where more of the device's parallelism fills (a GB10's
/// 20-core CPU: a line through 6K and 12K tokens priced 262K 36% slow), and
/// rises where a GPU's attention splits more (a GB10's CUDA and Vulkan: a
/// line through 64K and 128K priced 16K 25% to 78% slow; 2026-10-22).
pub const HISTORY_DEPTHS: [u64; 6] = [8192, 16384, 32768, 65536, 131072, 262144];

/// The part of the smallest store a history rung's rotation reaches that
/// the rotation may take: a rotation that would exceed it reads fewer sets,
/// and a rung one set of which exceeds it is not read. The job runs while no
/// model is loaded, but the OS and other processes hold some of each store,
/// which a store's capacity does not say (an 8 GB M1's Metal had 2.4 GB to
/// give, 2026-10-21).
const ROTATION_SHARE: u64 = 8;

/// The part of a history call's time below which its bytes' time from
/// memory leaves it timed over one argument set: half the tolerance a
/// median is resolved to ([`seismic::measure::MEDIAN_TOLERANCE`]), so
/// reading every byte from memory, with nothing of it overlapping the
/// call's other work, would move the call by less than its measurement can
/// tell. A GPU's attention reads near its memory's rate, far above it; a
/// CPU's 0.3% to 1% of its call (a 4-vCPU EPYC 7763, 2026-10-21), where a
/// rotation's pass of ten 95 ms calls made one sample a second (a 2-core
/// Ryzen 5600X, 2026-10-22).
const UNROTATED: f64 = seismic::measure::MEDIAN_TOLERANCE / 2.;

/// How many times the largest cache serving it a rotation spans (sized
/// beyond the cache, spec §2.10). Under the rotation's cyclic access an LRU
/// cache, or an approximation of one, keeps none of the bytes when they
/// come round again; a cache that kept a whole cache's worth would still
/// serve at most a quarter of them.
pub(super) const CACHE_MULTIPLE: u64 = 4;

/// The reference attention geometry (Qwen3.5-9B's): key/value heads, query
/// heads per key/value head, rotated pairs and unrotated columns of a head.
const KV_HEADS: u64 = 4;
const GROUP: u64 = 4;
const ROTARY_PAIRS: u64 = 32;
const STATIC_WIDTH: u64 = 192;
const HEAD_WIDTH: u64 = 2 * ROTARY_PAIRS + STATIC_WIDTH;

/// The query width of the reference attention, which the composition
/// chain's attention reads of its projection's product.
const QUERY_WIDTH: u64 = KV_HEADS * GROUP * HEAD_WIDTH;

/// One measured cost: its median, the interval its samples reached (none
/// when too few bound one) and their count.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeasuredCost {
    pub value: f64,
    pub interval: Option<(f64, f64)>,
    pub samples: u32,
}

impl MeasuredCost {
    /// `timing`'s seconds.
    fn of(timing: &Timing) -> Self {
        Self {
            value: timing.median,
            interval: timing.interval,
            samples: timing.samples,
        }
    }

    /// `units` over each of `timing`'s times: a rate, its interval from the
    /// times' (the slowest time bounds it below).
    pub(super) fn rate(units: f64, timing: &Timing) -> Self {
        Self {
            value: units / timing.median,
            interval: timing.interval.map(|(fastest, slowest)| (units / slowest, units / fastest)),
            samples: timing.samples,
        }
    }

    /// `timing`'s seconds beyond `device`, clamped at `0.0`: cross-run jitter
    /// or pipelined overlap can make a host timing fall below the median
    /// device time, which must never yield a negative step cost.
    fn beyond(timing: Timing, device: f64) -> Self {
        Self {
            value: (timing.median - device).max(0.0),
            interval: timing
                .interval
                .map(|(low, high)| ((low - device).max(0.0), (high - device).max(0.0))),
            samples: timing.samples,
        }
    }
}

/// The weight rate of one format along one allocation route of the
/// executor's placements: one of its storage kinds (`seismic::NativeKind`),
/// whose memory every path it is charged along allocates, so each path
/// along it has this rate.
#[derive(Clone, Debug, PartialEq)]
pub struct WeightRate {
    /// Weight bytes per second its `dense_expand` streams at one row (its
    /// decode form) with its weights along the route.
    pub bytes_per_second: MeasuredCost,
    /// The program's F.
    pub features: u64,
}

/// One allocation route's weight rates: the activation dtype's `A`, which
/// every estimate reads (rows, state and uploads along it), and each other
/// format's read along it. A route of device storage's placement holds a
/// load's weights, so every measured format is read along it; any other
/// holds rows alone.
#[derive(Clone, Debug, PartialEq)]
pub struct RouteCosts<A = Option<WeightRate>> {
    pub route: NativeKind,
    /// The activation dtype's (bf16) rate, its weights streaming from
    /// memory: along device storage's first route the probe, which the
    /// costs require ([`ExecutorCosts::first`]); along another, where read.
    pub activation: A,
    /// Each other format's rates, where its pilot was read.
    pub formats: Vec<(Element, FormatRates)>,
}

/// A format's rates along one route: its pilot's, its calls over one
/// argument set, and its rate streaming from memory, read over the sets
/// that span the cache (the pilot's own where memory cannot move its calls,
/// [`UNROTATED`]) once a job has read it.
#[derive(Clone, Debug, PartialEq)]
pub struct FormatRates {
    pub pilot: WeightRate,
    pub streamed: Option<WeightRate>,
}

/// The matrix throughput of one format.
#[derive(Clone, Debug, PartialEq)]
pub struct MatrixCosts {
    /// FLOPs per second of `dense_expand` at the executor's matrix rows.
    pub flops: MeasuredCost,
    /// The program's F.
    pub features: u64,
}

/// What the decode attention entry costs over one history layout, its
/// history in device storage along its first route: one sequence's call at
/// each rung of its ladder read, the `i`th at [`HISTORY_DEPTHS`]`[i]`
/// tokens, as far as the ladder was read.
#[derive(Clone, Debug, PartialEq)]
pub struct HistoryCosts {
    layout: KvCodec,
    /// The history bytes one token of the layout holds.
    per_token: u64,
    rungs: Vec<MeasuredCost>,
}

impl HistoryCosts {
    /// `layout`'s costs from the `rungs` its ladder read, at most one at
    /// each of [`HISTORY_DEPTHS`].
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

    /// Each rung read: its depth in tokens and one call's seconds there.
    pub fn rungs(&self) -> impl Iterator<Item = (u64, &MeasuredCost)> {
        HISTORY_DEPTHS.into_iter().zip(&self.rungs)
    }

    /// The ladder its rungs make ([`HistoryLadder`]), each rung's time at
    /// least that of every rung below it, as a call over more history takes
    /// no less time (a GB10's 20-core CPU read 16K tokens of affine history
    /// no slower than 8K, 2026-10-22).
    pub fn ladder(&self) -> HistoryLadder {
        HistoryLadder::new(self.per_token, self.rungs().map(|(depth, cost)| (depth, cost.value)))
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

/// The storage kind operands of `storage` are allocated in, whose routes
/// the costs measure: a graph run's inputs lie in upload storage
/// (`Tensor::upload`); host storage (`Tensor::shared`) holds shared words
/// and an expert bank's host tier, which a streamed layer's GPU reads in
/// place (the cost function's link line, `ExpertPass::lines`).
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
    /// The placement of `storage`.
    pub fn of(&self, storage: Storage) -> &Placement {
        match storage {
            Storage::Device => &self.device,
            Storage::Upload => &self.upload,
            Storage::Host => &self.host,
        }
    }
}

/// A figure no point of the costs measured, which the costs price from the
/// figures that were ([`ExecutorCosts`]).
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

/// How a step the walk reached ended without a figure ([`Stop`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cannot {
    /// Its point is recorded unobtainable.
    Point,
    /// It failed outside any point's timing.
    Failed,
}

/// A figure the walk reached and could not read, which the costs price from
/// the figures that were read ([`Derived`]) for good: no job has anything
/// left to measure of it, unlike a figure whose point is merely unrecorded
/// ([`StoredCosts::Complete`]'s `pending`).
#[derive(Clone, Debug, PartialEq)]
pub struct Unobtainable {
    pub figure: Derived,
    /// The step that ended, as the walk names it.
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
        write!(formatter, "{:?} cannot be read: step {} ended ({cannot}): {}", self.figure, self.step, self.reason)
    }
}

/// A figure the costs need beside the probe, which no other prices: the
/// costs are pending until it is read ([`StoredCosts::Missing`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Required {
    /// The launch cost.
    Launch,
    /// The step costs, pipelined and round trip.
    Step,
    /// The composition chain.
    Composition,
}

/// What the engine's kernels achieve on one executor: every figure an
/// estimate reads. Some are required: the probe, the activation dtype's rate
/// along device storage's first route, the walk's first point, and the
/// figures no other prices ([`Required`]: the launch and step costs and the
/// composition chain). Every other is held where it was read, and until
/// then priced from what was by its accessor ([`Derived`]), so the costs
/// give an estimate once the required figures are read, and a closer one
/// with every figure read after them.
#[derive(Clone, Debug, PartialEq)]
pub struct ExecutorCosts {
    /// Each storage kind's placement as the routes of its paths, in order:
    /// its weight rate is the slowest of theirs.
    pub placements: Placements,
    /// Device storage's first route, the activation dtype's rate along it
    /// the probe.
    pub first: RouteCosts<WeightRate>,
    /// Every other route of the placements.
    pub routes: Vec<RouteCosts>,
    /// The activation dtype's (bf16) matrix throughput, where read.
    pub activation_matrix: Option<MatrixCosts>,
    /// The decode form's row line, fitted from 4 and 8 rows of the chain
    /// format's ([`CHAIN_FORMAT`]) `dense_output` projection, where read.
    pub decode_line: Option<DecodeLine>,
    /// Each other format's matrix throughput, where it was measured.
    pub matrices: Vec<(Element, MatrixCosts)>,
    /// The dense history's costs.
    pub dense: HistoryCosts,
    /// The affine K8/V4 history's costs.
    pub affine: HistoryCosts,
    /// The composition chain as read: its sealed graph's device time, which
    /// over its calls as the other figures price them alone is the
    /// composition ratio ([`Self::composition`]).
    pub chain: ChainCost,
    /// Device seconds of one call inside a sealed graph.
    pub launch_seconds: MeasuredCost,
    /// Host seconds per run beyond its device time, runs queued back to back
    /// (decode with lookahead).
    pub step_pipelined_seconds: MeasuredCost,
    /// Host seconds of one submit and wait beyond its device time (decode
    /// without lookahead).
    pub step_round_trip_seconds: MeasuredCost,
    /// The figures the walk reached and could not read, each why: the ones
    /// of [`Self::derived`] no job will ever measure.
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
        let formats = self.chain.calls.iter().flat_map(Work::formats).collect::<Vec<_>>();
        let layouts = self.chain.calls.iter().filter_map(Work::layout).collect::<Vec<_>>();
        let priced = self.chain.layers as f64 * pricing::calls_seconds(&self.chain.calls, &self.rates(&formats, &layouts), depth)?;
        let timing = self.chain.timing;
        Ok(MeasuredCost {
            value: timing.median / priced,
            interval: timing.interval.map(|(low, high)| (low / priced, high / priced)),
            samples: timing.samples,
        })
    }

    /// The costs of `route`, a route of the placements: the activation
    /// dtype's bytes per second along it (the probe along device storage's
    /// first route, the rate read along another, and until read there, the
    /// probe), and each other format's rates.
    fn route(&self, route: NativeKind) -> (f64, &[(Element, FormatRates)]) {
        let probe = &self.first.activation;
        if route == self.first.route {
            return (probe.bytes_per_second.value, &self.first.formats);
        }
        let costs = self
            .routes
            .iter()
            .find(|costs| costs.route == route)
            .expect("every route of the placements has its costs");
        let activation = costs.activation.as_ref().unwrap_or(probe);
        (activation.bytes_per_second.value, &costs.formats)
    }

    /// Measured quantized fallback rate for an unmeasured quantized `format`
    /// along a route whose activation streaming rate is `activation`: picks a
    /// measured quantized reference (same class `is_trellis()` first, then
    /// `q4k`, then any measured quantized format) from `route_formats` or,
    /// where `route_formats` holds none (e.g. a host or secondary route), from
    /// device storage's first route, scaling by bytes-per-weight ratio
    /// (preserving decoded weights/s) and capping at `activation`.
    fn quantized_fallback_rate(
        &self,
        route_formats: &[(Element, FormatRates)],
        activation: f64,
        format: Element,
    ) -> Option<f64> {
        fn pick(
            list: &[(Element, FormatRates)],
            is_trellis: bool,
        ) -> Option<(Element, &FormatRates)> {
            if is_trellis {
                if let Some((f, r)) = list.iter().find(|(f, _)| f.is_trellis()) {
                    return Some((*f, r));
                }
            }
            if let Some((f, r)) = list.iter().find(|(f, _)| f.representation() == "q4k") {
                return Some((*f, r));
            }
            list.iter()
                .find(|(f, _)| f.logical_group().is_some())
                .map(|(f, r)| (*f, r))
        }
        let is_trellis = format.is_trellis();
        let (ref_fmt, ref_rates, ref_act) = if let Some((f, r)) = pick(route_formats, is_trellis) {
            (f, r, activation)
        } else {
            let (f, r) = pick(&self.first.formats, is_trellis)?;
            (f, r, self.first.activation.bytes_per_second.value)
        };
        let ref_rate = ref_rates.streamed.as_ref().map_or_else(
            || ref_rates.pilot.bytes_per_second.value.min(ref_act),
            |streamed| streamed.bytes_per_second.value,
        );
        let ratio = match (expand_weight_bytes(format, HIDDEN), expand_weight_bytes(ref_fmt, HIDDEN)) {
            (Ok(fmt_bytes), Ok(ref_bytes)) if ref_bytes > 0 => fmt_bytes as f64 / ref_bytes as f64,
            _ => 1.0,
        };
        Some((ref_rate * ratio).min(activation))
    }

    /// The bytes per second of `format` along `route`: its rate streaming
    /// from memory; until a job reads it, the slower of its pilot's rate and
    /// the activation dtype's along the route, as a call takes at least its
    /// arithmetic (which its pilot reads from a cache) and at least its
    /// bytes' time from memory. Where an unmeasured quantized format has no
    /// pilot yet, it inherits a measured quantized reference (same class or
    /// `Q4_K`, measured in `CostWalk::Required`) scaled by bytes-per-weight
    /// rather than raw `BF16` bandwidth; dense floating-point formats without
    /// a pilot fall back to the activation dtype's rate.
    pub fn route_rate(&self, route: NativeKind, format: Element) -> f64 {
        let (activation, formats) = self.route(route);
        if format == Element::bf16() {
            return activation;
        }
        match formats.iter().find(|(read, _)| *read == format) {
            Some((_, rates)) => rates.streamed.as_ref().map_or_else(
                || rates.pilot.bytes_per_second.value.min(activation),
                |streamed| streamed.bytes_per_second.value,
            ),
            None if format.logical_group().is_some() => {
                self.quantized_fallback_rate(formats, activation, format).unwrap_or(activation)
            }
            None => activation,
        }
    }

    /// Whether every route of `storage`'s placement has its activation
    /// dtype's rate read, so its weight rates are measured along it, not
    /// priced from device storage's probe.
    pub fn reads_along(&self, storage: Storage) -> bool {
        let placement = self.placements.of(storage);
        std::iter::once(&placement.first).chain(&placement.rest).all(|&route| {
            route == self.first.route
                || self.routes.iter().any(|costs| costs.route == route && costs.activation.is_some())
        })
    }

    /// Why a route of `storage`'s placement has no activation rate read
    /// ([`Self::reads_along`]) though the walk reached it: none while its
    /// point is merely unrecorded, which a job measures.
    pub fn unobtainable_along(&self, storage: Storage) -> Option<&Unobtainable> {
        let placement = self.placements.of(storage);
        std::iter::once(&placement.first).chain(&placement.rest).find_map(|&route| {
            self.unobtainable.iter().find(|unread| unread.figure == Derived::ActivationRate(route))
        })
    }

    /// The bytes per second of `format` in `storage`: the slowest rate of
    /// its placement's paths, since a load's bytes may lie along any of
    /// them.
    pub fn weight_rate(&self, storage: Storage, format: Element) -> f64 {
        let placement = self.placements.of(storage);
        placement.rest.iter().fold(
            self.route_rate(placement.first, format),
            |slowest, route| slowest.min(self.route_rate(*route, format)),
        )
    }

    /// The matrix throughput of weights resident as `format`: its measured
    /// throughput; until a job measures it, its pilot's arithmetic rate at
    /// one row along device storage's first route scaled by the activation
    /// dtype's measured matrix-to-one-row ratio (`activation / bf16_one_row`),
    /// capped at `activation`. On a CPU, `activation / bf16_one_row ≈ 1` (8
    /// rows take about 8 one-row times), preserving one-row CPU scaling; on a
    /// GPU, where one-row calls are memory-bandwidth-bound and multi-row
    /// matrix calls reach 30×–100× higher tensor-core throughput, scaling by
    /// the activation ratio prevents a 30×–100× underestimate when a format's
    /// 1-row pilot is measured before its matrix throughput, while capping at
    /// `activation` prevents narrower decoded formats from exceeding bf16
    /// arithmetic. Where its pilot could not be read, `activation` itself
    /// (falling back to the probe's one-row rate before `activation_matrix` is
    /// read).
    pub fn matrix_flops(&self, format: Element) -> f64 {
        let bf16_one_row = one_row_flops(Element::bf16(), &self.first.activation);
        let activation = self
            .activation_matrix
            .as_ref()
            .map_or(bf16_one_row, |matrix| matrix.flops.value);
        if format == Element::bf16() {
            return activation;
        }
        if let Some((_, matrix)) = self.matrices.iter().find(|(read, _)| *read == format) {
            return matrix.flops.value;
        }
        match self.first.formats.iter().find(|(read, _)| *read == format) {
            Some((_, rates)) => {
                let scale = activation / bf16_one_row;
                (one_row_flops(format, &rates.pilot) * scale).min(activation)
            }
            None if format.logical_group().is_some() => {
                let pick_matrix = || -> Option<f64> {
                    if format.is_trellis() {
                        if let Some((_, m)) = self.matrices.iter().find(|(f, _)| f.is_trellis()) {
                            return Some(m.flops.value);
                        }
                    }
                    if let Some((_, m)) = self.matrices.iter().find(|(f, _)| f.representation() == "q4k") {
                        return Some(m.flops.value);
                    }
                    self.matrices
                        .iter()
                        .find(|(f, _)| f.logical_group().is_some())
                        .map(|(_, m)| m.flops.value)
                };
                if let Some(ref_flops) = pick_matrix() {
                    return ref_flops.min(activation);
                }
                let pick_pilot = || -> Option<(Element, &FormatRates)> {
                    if format.is_trellis() {
                        if let Some((f, r)) = self.first.formats.iter().find(|(f, _)| f.is_trellis()) {
                            return Some((*f, r));
                        }
                    }
                    if let Some((f, r)) = self.first.formats.iter().find(|(f, _)| f.representation() == "q4k") {
                        return Some((*f, r));
                    }
                    self.first
                        .formats
                        .iter()
                        .find(|(f, _)| f.logical_group().is_some())
                        .map(|(f, r)| (*f, r))
                };
                match pick_pilot() {
                    Some((ref_fmt, ref_rates)) => {
                        let scale = activation / bf16_one_row;
                        (one_row_flops(ref_fmt, &ref_rates.pilot) * scale).min(activation)
                    }
                    None => activation,
                }
            }
            None => activation,
        }
    }

    /// The figures no point measured, of every format `backend` measures
    /// ([`measured_formats`]): priced where an estimate reads them.
    pub fn derived(&self, backend: seismic::BackendName) -> Vec<Derived> {
        let others = measured_formats(backend)
            .iter()
            .copied()
            .filter(|format| *format != Element::bf16())
            .collect::<Vec<_>>();
        let device = &self.placements.device;
        let rates = std::iter::once(device.first)
            .chain(device.rest.iter().copied())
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
        let unread = self.activation_matrix.is_none().then_some(Derived::ActivationMatrix);
        let decode_line = self.decode_line.is_none().then_some(Derived::DecodeLine);
        activations
            .chain(rates)
            .chain(unread)
            .chain(decode_line)
            .chain(histories)
            .chain(matrices)
            .collect()
    }

    /// The decode attention costs of history stored as `layout`; none for
    /// a layout no native attention entry reads, which no load stores.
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
    /// ([`HistoryCosts::ladder`]), measured along device storage's first
    /// route, its seconds per byte scaled up by the slowest route of the
    /// placement against that one (in the activation dtype the history
    /// holds), since the kernel reads no faster than the path its history
    /// lies along (spec §2.14); or why no native attention entry reads it.
    fn history_figure(&self, layout: Layout) -> Result<HistoryFigure, PriceError> {
        let codec = HISTORY_CODECS
            .into_iter()
            .find(|codec| codec.identity() == layout.0)
            .unwrap_or_else(|| panic!("invariant violated: no history codec is {layout:?}"));
        let history = self.history(codec).map_err(|error| match error {
            AssessmentError::Demand(reason) => PriceError::History(reason),
            other => PriceError::History(other.to_string()),
        })?;
        let along = self.route_rate(self.placements.device.first, Element::bf16());
        Ok(HistoryFigure { ladder: history.ladder(), along, slowdown: self.weight_rate(Storage::Device, Element::bf16()) / along })
    }

    /// The rates of `formats` and `layouts` beside the activation dtype's
    /// (bf16), each format's in every storage ([`Self::weight_rate`],
    /// [`Self::matrix_flops`]) and each layout's history figure: the plain
    /// figures a census of them is priced at.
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
        let decode = self.decode_line.map(|line| match chain_element(self.first.route.backend) {
            Some(chain) => DecodeLine {
                reference_flops: Some(self.matrix_flops(chain)),
                ..line
            },
            None => line,
        });
        Rates {
            activation,
            weights: Storage::ALL.iter().flat_map(|&storage| read.iter().map(move |&format| (storage, format, self.weight_rate(storage, element_of(format))))).collect(),
            flops: read.iter().map(|&format| (format, self.matrix_flops(element_of(format)))).collect(),
            history,
            launch: self.launch(),
            decode,
        }
    }

    /// The figures the launches of `censuses` are priced at: the rates of
    /// their formats and layouts ([`Self::rates`]), the composition ratio
    /// ([`Self::composition`]) and the step costs.
    pub fn figures(&self, censuses: &[&Census]) -> Figures {
        let formats = censuses.iter().flat_map(|census| census.formats()).collect::<Vec<_>>();
        let layouts = censuses.iter().flat_map(|census| census.layouts()).collect::<Vec<_>>();
        Figures {
            rates: self.rates(&formats, &layouts),
            composition: self.composition().map(|composition| composition.value).map_err(|error| match error {
                AssessmentError::Demand(reason) => PriceError::Composition(reason),
                other => PriceError::Composition(other.to_string()),
            }),
            step_pipelined: self.step_pipelined_seconds.value,
            step_round_trip: self.step_round_trip_seconds.value,
        }
    }

    /// Whether the costs read host storage's routes, the link line's
    /// ([`Self::reads_along`], [`Self::unobtainable_along`]).
    pub fn host_reads(&self) -> magnitude_cost_model::HostReads {
        match (self.reads_along(Storage::Host), self.unobtainable_along(Storage::Host)) {
            (true, _) => magnitude_cost_model::HostReads::Read,
            (false, Some(unread)) => magnitude_cost_model::HostReads::Unobtainable(unread.to_string()),
            (false, None) => magnitude_cost_model::HostReads::Unread,
        }
    }
}

/// Every history codec a load can store.
const HISTORY_CODECS: [KvCodec; 3] = [KvCodec::Dense, KvCodec::AffineK8V4, KvCodec::RotatedK4V4];

/// Why executor costs could not be measured or derived.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutorCostsError {
    pub message: String,
    /// Structured memory-capacity refusal `(required, available)` preserved from
    /// `seismic::TensorError`, `seismic::CallError`, `seismic::WorkflowError`,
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

impl FailureCause for seismic::WorkflowError {
    fn capacity_refusal(&self) -> Option<(u64, u64)> {
        self.capacity_refusal()
    }

    fn is_device_lost(&self) -> bool {
        self.is_device_lost()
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

impl FailureCause for seismic::PreparationError {}
impl FailureCause for seismic::measure::StoreError {}
impl FailureCause for seismic::CheckedBundleError {}
impl FailureCause for seismic::LoadError {}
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
impl FailureCause for crate::programs::graph::GraphError {}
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
        /// The records the costs were derived from, in the walk's order:
        /// the evidence they are a function of.
        records: Vec<(PointKey, Record)>,
        /// Whether a later point no record holds is still to be measured:
        /// its figure is priced until it is.
        pending: bool,
    },
    /// A point of a required figure (the probe, or one of [`Required`])
    /// that no record holds: never attempted, or not to its end.
    Missing(PointKey),
}

impl StoredCosts {
    /// [`Self::outstanding`] of a retrace's verdict: an error is a terminal
    /// one (a required figure recorded unobtainable, which plans as
    /// unavailable), so a job has nothing to measure of it.
    pub fn outstanding_of(stored: &Result<Self, ExecutorCostsError>) -> Option<CostWalk> {
        match stored {
            Ok(stored) => stored.outstanding(),
            Err(_) => None,
        }
    }

    /// The first part of the walk with a point no record holds, which the
    /// job has points of left to measure, and every part after it: the
    /// required figures while one is unread, else the whole while a later
    /// point is; none once every point is held.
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
            Ok(Self::Missing(_)) => {
                super::Priced::Pending(super::PendingPrices::standing(super::PointRequest::Costs(CostWalk::Required)))
            }
            Err(error) => super::Priced::Unavailable(error.to_string()),
        }
    }
}

/// What a measurement job did ([`super::requests::measure`]).
#[derive(Debug)]
pub struct Measurement {
    /// Why a request's measuring ended before its end where no visited
    /// point's outcome says: the probe's kernel identity that cannot be
    /// derived, or a placement the executor lacks.
    pub ended: Vec<ExecutorCostsError>,
    /// Why a figure could not be read outside its points' timings: it stays
    /// priced.
    pub failures: Vec<ExecutorCostsError>,
    /// What the job's points were made in and from, which its caller
    /// releases once it has reported the job: every record is stored by
    /// then. Dropping it waits for the compiles the formation began and
    /// tears the device down (0.44-0.50 s past a GB10's CUDA job,
    /// 2026-11-07), so a job's own process ends without dropping
    /// it, as by a kill, once the programs it compiled are stored (the
    /// process's one store settled, `seismic::ProgramStore::settle`).
    pub held: Held,
}

/// The storage a job's points' rotations viewed and the kernels it formed.
pub struct Held {
    _backings: Backings,
    _programs: Option<Formed>,
}

/// A job's programs and the thread forming them, which ends with the job
/// ([`ProgramSet::form`]): dropping it waits for that thread, so no
/// formation outlives the job that held it, and none is driving the
/// device as the process that ran the job tears down.
struct Formed {
    programs: Programs,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Drop for Formed {
    fn drop(&mut self) {
        self.programs.formation.close();
        if let Some(thread) = self.thread.take() {
            // The thread catches its jobs' panics, so it ends by returning.
            thread.join().expect("the formation thread ends by returning");
        }
    }
}

impl fmt::Debug for Held {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("Held")
    }
}

/// The least cache a path is bounded by: 256 MiB, the largest memory-side
/// cache shipping (AMD MI300X's Infinity Cache). It is a floor even where a
/// device reports a cache: no API reports a memory-side cache (Infinity
/// Cache, Apple's SLC), which can sit behind a reported L2, nor any Metal or
/// Vulkan device's cache, so no smaller bound is known to clear one.
const UNREPORTED_CACHE: u64 = 256 << 20;

/// Why a step has no timing: for the probe, how the walk ended without its
/// costs ([`walk`]).
enum Stop<M> {
    /// A point no record holds, which nothing measures here: its key where
    /// times come from records alone, and never where every point is timed
    /// (`M` is uninhabited).
    Missing(M),
    /// A point cannot be timed: it failed, or is recorded unobtainable. The
    /// job's visited points report it.
    Point(ExecutorCostsError),
    /// The step failed outside any point's timing: a kernel's identity, a
    /// layout's planes, a placement, a record store that cannot be read.
    Failed(ExecutorCostsError),
    /// The job's time ended before the point was begun: it is not
    /// recorded, and the next job measures it ([`Measured::ends`]). Never
    /// where times come from records alone.
    Expired,
    /// The logical device was lost (`ExecutionError::DeviceLost`) while
    /// building or timing a point: the walk aborts immediately without
    /// attempting any further points on the dead device.
    DeviceLost(ExecutorCostsError),
}

impl<M> From<ExecutorCostsError> for Stop<M> {
    fn from(error: ExecutorCostsError) -> Self {
        Self::Failed(error)
    }
}

/// What a point is: its kernels, the configuration of each and what is
/// timed, which its key names and which the job forms and times.
struct PointSpec {
    kernels: Vec<KernelIdentity>,
    /// The shape every size of the point shares.
    configuration: BTreeMap<String, u64>,
    /// Its sized dimensions and argument sets.
    point: BTreeMap<String, u64>,
}

pub(super) fn named(values: &[(&str, u64)]) -> BTreeMap<String, u64> {
    values
        .iter()
        .map(|(name, value)| ((*name).to_owned(), *value))
        .collect()
}

impl PointSpec {
    fn new(
        kernels: Vec<KernelIdentity>,
        configuration: &[(&str, u64)],
        point: &[(&str, u64)],
    ) -> Self {
        Self {
            kernels,
            configuration: named(configuration),
            point: named(point),
        }
    }
}

/// The kernels a point forms, by entry, element bindings and the values its
/// statics take.
pub(super) struct Formation<E: Entry> {
    entry: BoundEntry<E>,
    values: Vec<(&'static str, u64)>,
}

impl<E: Entry> Clone for Formation<E> {
    fn clone(&self) -> Self {
        Self {
            entry: self.entry.clone(),
            values: self.values.clone(),
        }
    }
}

/// A walk's program: its formation on the walk's backend, and its source
/// identity there, derived the first time a step keys a point by it and
/// read by every step after, never derived again ([`ProgramSet::new`]). A
/// formation without one keeps why, which fails only the steps that name
/// it.
pub(super) struct Program<E: Entry> {
    formation: Formation<E>,
    backend: seismic::BackendName,
    tensor_ops: bool,
    identity: std::sync::OnceLock<Result<KernelIdentity, ExecutorCostsError>>,
}

impl<E: Entry> Clone for Program<E> {
    fn clone(&self) -> Self {
        Self {
            formation: self.formation.clone(),
            backend: self.backend,
            tensor_ops: self.tensor_ops,
            identity: self.identity.clone(),
        }
    }
}

impl<E: Entry> Program<E> {
    fn of(formation: Formation<E>, backend: seismic::BackendName, tensor_ops: bool) -> Self {
        Self { formation, backend, tensor_ops, identity: std::sync::OnceLock::new() }
    }

    /// Its source identity on the set's backend ([`Formation::identity`]).
    fn identity(&self) -> Result<KernelIdentity, ExecutorCostsError> {
        self.identity
            .get_or_init(|| self.formation.identity(self.backend, self.tensor_ops))
            .clone()
    }

    /// Formed on `device` ([`Formation::form`]).
    fn form(&self, device: &Device, rows: Option<(u64, u64)>) -> Result<NativeKernel<E>, ExecutorCostsError> {
        self.formation.form(device, rows)
    }
}

/// The rows a formed projection serves: one, a decode step's, or the
/// matrix throughput's ([`Sizes`]). A kernel formed for one forms only the
/// launches those rows select, and is never called at others.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rows {
    Decode,
    Matrix,
}

impl Rows {
    fn count(self, sizes: Sizes) -> u64 {
        match self {
            Self::Decode => 1,
            Self::Matrix => sizes.matrix_rows,
        }
    }
}

/// The selected-rows dimension of `dense_expand` and `dense_output`, by
/// which their launches choose between GEMV and GEMM.
const SELECTED_ROWS: &str = "O";

impl<E: Entry> Formation<E> {
    pub(super) fn new(entry: BoundEntry<E>, values: &[(&'static str, u64)]) -> Self {
        Self {
            entry,
            values: values.to_vec(),
        }
    }

    /// The statics its declaration on `backend` names, from its values.
    fn statics(
        &self,
        backend: seismic::BackendName,
    ) -> Result<NativeSpecialization, ExecutorCostsError> {
        let implementation = seismic::generated::native_implementation_for_backend::<E>(backend)
            .map_err(|error| failed(E::NAME)(&error))?
            .ok_or_else(|| {
                ExecutorCostsError::new(format!(
                    "`{}` has no {} implementation",
                    E::NAME,
                    backend.as_str()
                ))
            })?;
        let mut statics = NativeSpecialization::new();
        for name in &implementation.statics {
            let value = self
                .values
                .iter()
                .find(|(candidate, _)| candidate == name)
                .map(|(_, value)| *value)
                .ok_or_else(|| {
                    ExecutorCostsError::new(format!("`{}` declares `{name}` static, not given", E::NAME))
                })?;
            statics = statics.with_static(name.clone(), value);
        }
        Ok(statics)
    }

    /// Its source identity on `backend`, formable without opening a device.
    pub(super) fn identity(
        &self,
        backend: seismic::BackendName,
        tensor_ops: bool,
    ) -> Result<KernelIdentity, ExecutorCostsError> {
        KernelIdentity::of(backend, tensor_ops, &self.entry, &self.statics(backend)?)
            .map_err(|error| failed(E::NAME)(&error))
    }

    /// Formed on `device` at its default specialization, its calls held to
    /// `low..=high` selected rows where given.
    pub(super) fn form(
        &self,
        device: &Device,
        rows: Option<(u64, u64)>,
    ) -> Result<NativeKernel<E>, ExecutorCostsError> {
        let specialization = self.default(device)?;
        let specialization = match rows {
            Some((low, high)) => specialization.with_range(SELECTED_ROWS, low, high),
            None => specialization,
        };
        self.prepare(device, &specialization)
    }

    /// Formed on `device` at its default specialization with its parameter
    /// `name` at `value`; a configuration the device does not admit is
    /// refused as its declaration refuses it.
    #[cfg(feature = "machine-line")]
    pub(super) fn form_at(
        &self,
        device: &Device,
        (name, value): (&str, u64),
    ) -> Result<NativeKernel<E>, ExecutorCostsError> {
        self.prepare(device, &self.default(device)?.with_param(name, value))
    }

    /// Its default specialization on `device`.
    fn default(&self, device: &Device) -> Result<NativeSpecialization, ExecutorCostsError> {
        let statics = self.statics(device.backend())?;
        self.entry
            .default_specialization(device, &statics)
            .map_err(|error| failed(E::NAME)(&error))?
            .ok_or_else(|| {
                ExecutorCostsError::new(format!("`{}` admits nothing at {statics:?}", E::NAME))
            })
    }

    fn prepare(
        &self,
        device: &Device,
        specialization: &NativeSpecialization,
    ) -> Result<NativeKernel<E>, ExecutorCostsError> {
        self.entry
            .prepare(device, specialization)
            .map_err(|error| failed(E::NAME)(&error))
    }
}

/// The cost walk's own programs: one `dense_expand` per measured format, the
/// chain's `dense_output`, the decode attention over each layout and
/// `conditioning_overlay`. Held in [`ProgramSet::walk`] only when the job
/// includes a cost walk.
#[derive(Clone)]
struct WalkPrograms {
    sizes: Sizes,
    /// Each measured format with its F and program.
    expands: Vec<(Element, u64, Program<dense_expand::Entry>)>,
    /// The format the composition chain's projections are resident in.
    chain: Element,
    /// The chain's down projection, at its format's F.
    output: Program<dense_output::Entry>,
    dense: Program<attention_decode::Entry>,
    affine: Program<attention_decode_k8v4::Entry>,
    copy: Program<conditioning_overlay::Entry>,
}

impl WalkPrograms {
    /// Fixed walk kernels besides one `dense_expand` per measured format:
    /// `output`, `dense`, `affine`, `copy`.
    const BESIDE_KERNELS: u64 = 4;

    /// Total native kernels prepared by a cost walk over `measured_formats`
    /// formats — single source of truth shared by [`Self::kernels`] and
    /// [`ExecutorCosts::backings`].
    const fn kernel_count(measured_formats: usize) -> u64 {
        measured_formats as u64 + Self::BESIDE_KERNELS
    }

    #[cfg(test)]
    fn kernels(&self) -> u64 {
        let Self { sizes: _, expands, chain: _, output, dense, affine, copy } = self;
        let beside = [output as &dyn std::any::Any, dense, affine, copy].len() as u64;
        debug_assert_eq!(beside, Self::BESIDE_KERNELS);
        Self::kernel_count(expands.len())
    }

    fn new(
        backend: seismic::BackendName,
        tensor_ops: bool,
        sizes: Sizes,
        formats: &[Element],
        chain: Element,
        largest: u64,
    ) -> Result<Self, ExecutorCostsError> {
        let expands = formats
            .iter()
            .map(|&format| {
                let features = features(sizes, format, largest)?;
                Ok((format, features, Program::of(expand(format, features), backend, tensor_ops)))
            })
            .collect::<Result<Vec<_>, ExecutorCostsError>>()?;
        Ok(Self {
            sizes,
            output: Program::of(output(chain, features(sizes, chain, largest)?), backend, tensor_ops),
            expands,
            chain,
            dense: Program::of(attend::<attention_decode::Entry>(KvCodec::Dense)?, backend, tensor_ops),
            affine: Program::of(attend::<attention_decode_k8v4::Entry>(KvCodec::AffineK8V4)?, backend, tensor_ops),
            copy: Program::of(copy(), backend, tensor_ops),
        })
    }

    fn expand(&self, format: Element) -> (u64, &Program<dense_expand::Entry>) {
        let (_, features, formation) = self
            .expands
            .iter()
            .find(|(measured, _, _)| *measured == format)
            .expect("every measured format has a program");
        (*features, formation)
    }
}

/// Every kernel a measurement job forms: the cost walk's programs (present
/// only when the job includes a cost walk) and every convert launch the job's
/// requests will measure.
#[derive(Clone)]
pub(super) struct ProgramSet {
    walk: Option<WalkPrograms>,
    /// Every convert launch the job's requests will measure, in request order.
    converts: Vec<(ConvertForm, Program<routed_land::Entry>)>,
}

impl ProgramSet {
    /// The native programs the set prepares: the walk's (when present) plus
    /// every queued convert launch.
    #[cfg(test)]
    fn kernels(&self) -> u64 {
        self.walk.as_ref().map_or(0, WalkPrograms::kernels) + self.converts.len() as u64
    }

    /// A set holding only `converts` (for a job with no cost walk).
    pub(super) fn converts(executor: &Executor, converts: &[ConvertForm]) -> Self {
        let backend = executor.backend();
        let tensor_ops = executor.forms_tensor_operations();
        let converts = converts
            .iter()
            .map(|&form| (form, Program::of(form.land(), backend, tensor_ops)))
            .collect();
        Self { walk: None, converts }
    }

    /// A set holding the cost walk's programs for `executor` plus `converts`.
    pub(super) fn with_walk(
        executor: &Executor,
        converts: &[ConvertForm],
    ) -> Result<Self, ExecutorCostsError> {
        let backend = executor.backend();
        let tensor_ops = executor.forms_tensor_operations();
        let largest = executor.limits().max_allocation.bytes();
        let chain = chain_element(backend).ok_or_else(|| {
            ExecutorCostsError::new(format!(
                "{CHAIN_FORMAT:?} has no resident form on {}",
                backend.as_str()
            ))
        })?;
        Self::new(
            backend,
            tensor_ops,
            Sizes::of(executor),
            measured_formats(backend),
            chain,
            largest,
            converts,
        )
    }

    /// The programs of `formats` ([`measured_formats`]) at `sizes` on an
    /// executor of `backend` whose largest allocation is `largest`, the
    /// chain in `chain`, plus every convert form `converts` the job measures.
    fn new(
        backend: seismic::BackendName,
        tensor_ops: bool,
        sizes: Sizes,
        formats: &[Element],
        chain: Element,
        largest: u64,
        converts: &[ConvertForm],
    ) -> Result<Self, ExecutorCostsError> {
        let walk = WalkPrograms::new(backend, tensor_ops, sizes, formats, chain, largest)?;
        let converts = converts
            .iter()
            .map(|&form| (form, Program::of(form.land(), backend, tensor_ops)))
            .collect();
        Ok(Self { walk: Some(walk), converts })
    }

    /// The walk's programs, for callers inside a cost walk.
    fn walk(&self) -> &WalkPrograms {
        self.walk
            .as_ref()
            .expect("a cost walk's ProgramSet holds its walk programs")
    }

    /// `format`'s F and program.
    fn expand(&self, format: Element) -> (u64, &Program<dense_expand::Entry>) {
        self.walk().expand(format)
    }

    /// Every program formed on `device` on the host's threads
    /// (`seismic::Workers`, which tuning forms its programs on), each kernel
    /// the cache holds loaded, not compiled. They form on a thread of their
    /// own, the walk's early reads first, while the walk goes on:
    /// a point waits only for its own kernels, and a compile is host work
    /// while most points are timed on the device; a point that touches the
    /// host holds the formation between programs ([`Programs::quiet`]). A
    /// point begun waits for its kernels however long they take to form,
    /// none of it its samples' time, and each is kept in the program store
    /// as it forms, for every later job and load: forming is never cut by
    /// the job's time. No program begins once the walks are done
    /// ([`Compiles::close`]), as no point could read it.
    fn form(&self, device: &Device) -> Formed {
        let host = matches!(
            device
                .topology()
                .physical_device(device.info().physical())
                .map(|physical| physical.identity()),
            Some(seismic::PhysicalIdentity::Host { .. })
        );
        let programs = Programs {
            host,
            walk: self.walk.as_ref().map(|walk| FormedWalkPrograms {
                expands: walk
                    .expands
                    .iter()
                    .map(|(format, _, _)| (*format, Pending::new(), Pending::new()))
                    .collect(),
                decode_line: Pending::new(),
                output: Pending::new(),
                dense: Pending::new(),
                affine: Pending::new(),
                copy: Pending::new(),
            }),
            converts: self
                .converts
                .iter()
                .map(|(form, _)| (*form, Pending::new()))
                .collect(),
            formation: Arc::default(),
        };
        let (set, device, forming) = (self.clone(), device.clone(), programs.clone());
        // The formation works for the measurement, which waits for its
        // programs: a panic forming one ends as one on the measuring thread
        // would, and reaches every wait for a program with its cause.
        let measuring = seismic::threads::Submitter::here();
        let thread = seismic::threads::spawn("measurement-formation", move || {
            let jobs = if let Some(walk) = &set.walk {
                let index = |format: Element| {
                    walk.expands
                        .iter()
                        .position(|(measured, _, _)| *measured == format)
                        .expect("every measured format has a program")
                };
                let (activation, chain) = (index(Element::bf16()), index(walk.chain));
                let mut others: Vec<usize> = (0..walk.expands.len())
                    .filter(|&other| other != activation && other != chain)
                    .collect();
                others.sort_by_key(|&other| format_priority(walk.expands[other].0));
                let decodes = others.iter().map(|&other| Job::Expand(other, Rows::Decode));
                let matrices = others.iter().map(|&other| Job::Expand(other, Rows::Matrix));
                // The probe's program comes first, so the probe waits on no
                // other compile however few the host's threads; then every
                // convert form the job will measure (compiling off the
                // measuring thread while the required walk and storage probe
                // run) and the programs of the plan's early points ([`plan`]),
                // so those wait on no other format's. The attention programs
                // are one long compile each (the affine one's 1.2 s alone on
                // an RTX 3090's Vulkan, against 0.7 s for a decode projection):
                // they start next, beside the short ones the weight rates
                // read, so each has formed by its history's points.
                let mut jobs = vec![Job::Expand(activation, Rows::Decode)];
                jobs.extend((0..set.converts.len()).map(Job::Convert));
                jobs.extend([
                    Job::Affine,
                    Job::Dense,
                    Job::Expand(chain, Rows::Decode),
                    Job::Copy,
                    Job::Output,
                    Job::Expand(activation, Rows::Matrix),
                    Job::Expand(chain, Rows::Matrix),
                    Job::DecodeLine,
                ]);
                // The chain's format is a backend's resident form of Q4_K,
                // which may be the activation dtype's.
                jobs.dedup();
                jobs.extend(decodes.chain(matrices));
                jobs
            } else {
                (0..set.converts.len()).map(Job::Convert).collect()
            };
            let formed = measuring.run(|| {
                if let Some((first, rest)) = jobs.split_first() {
                    if set.walk.is_some() {
                        // Form the probe's kernel first, completely uncontended and outside
                        // `Compiles::begin()`, so `walk.probe` can hold background formation
                        // while its own kernel compiles and establishes the sustained clock
                        // without starving behind ~35-40 unrelated compiles.
                        if !forming.formation.is_closed() {
                            forming.form(&set, &device, *first);
                        }
                        seismic::Workers::of_the_host().each(rest, |job| {
                            let Some(_compiling) = forming.formation.begin() else {
                                return;
                            };
                            forming.form(&set, &device, *job);
                        });
                    } else {
                        seismic::Workers::of_the_host().each(&jobs, |job| {
                            let Some(_compiling) = forming.formation.begin() else {
                                return;
                            };
                            forming.form(&set, &device, *job);
                        });
                    }
                }
            });
            if let Err(panic) = formed {
                forming.abandon(&panic);
            }
        })
        .expect("the host starts the formation thread");
        Formed { programs, thread: Some(thread) }
    }
}

impl Programs {
    /// Form `job`'s program of `set` on `device` and set it.
    fn form(&self, set: &ProgramSet, device: &Device, job: Job) {
        match job {
            Job::Expand(index, rows) => {
                let (walk, formed_walk) = (set.walk(), self.walk());
                let (_, decode, matrix) = &formed_walk.expands[index];
                let count = rows.count(walk.sizes);
                let formed = walk.expands[index].2.form(device, Some((count, count)));
                match rows {
                    Rows::Decode => decode.set(formed),
                    Rows::Matrix => matrix.set(formed),
                }
            }
            Job::DecodeLine => {
                let low = DECODE_LINE_ROWS[0];
                let high = DECODE_LINE_ROWS[DECODE_LINE_ROWS.len() - 1];
                self.walk()
                    .decode_line
                    .set(set.walk().output.form(device, Some((low, high))));
            }
            Job::Copy => self.walk().copy.set(set.walk().copy.form(device, None)),
            Job::Dense => self.walk().dense.set(set.walk().dense.form(device, None)),
            Job::Affine => self.walk().affine.set(set.walk().affine.form(device, None)),
            Job::Output => self.walk().output.set(set.walk().output.form(device, Some((1, 1)))),
            Job::Convert(index) => {
                self.converts[index]
                    .1
                    .set(set.converts[index].1.form(device, None));
            }
        }
    }
}

/// One program [`ProgramSet::form`] forms.
#[derive(Clone, Copy, PartialEq)]
enum Job {
    Expand(usize, Rows),
    DecodeLine,
    Copy,
    Dense,
    Affine,
    Output,
    Convert(usize),
}

/// The F of `format`'s program: the executor's ([`Sizes`]), halved while a
/// weight of it exceeds the executor's largest allocation.
fn features(sizes: Sizes, format: Element, largest: u64) -> Result<u64, ExecutorCostsError> {
    let mut features = sizes.features;
    while expand_weight_bytes(format, features)? / 2 > largest {
        features /= 2;
        if features < QUERY_WIDTH {
            return Err(ExecutorCostsError::new(format!(
                "the largest allocation holds no {} weight of {QUERY_WIDTH} rows",
                format.name()
            )));
        }
    }
    Ok(features)
}

/// The cost walk's kernels as formed on the job's device. Present in
/// [`Programs::walk`] only when the job includes a cost walk.
#[derive(Clone)]
struct FormedWalkPrograms {
    /// Each measured format's program for decode, then for the matrix
    /// throughput.
    expands: Vec<(
        Element,
        Forming<dense_expand::Entry>,
        Forming<dense_expand::Entry>,
    )>,
    /// The chain format's `dense_output` formed for the 4-row and 8-row
    /// decode line points.
    decode_line: Forming<dense_output::Entry>,
    /// The chain's down projection, for decode.
    output: Forming<dense_output::Entry>,
    dense: Forming<attention_decode::Entry>,
    affine: Forming<attention_decode_k8v4::Entry>,
    copy: Forming<conditioning_overlay::Entry>,
}

/// The job's kernels as formed on the job's device, each with why it could
/// not be where it failed: the points of a kernel that failed record its
/// failure as their own.
#[derive(Clone)]
struct Programs {
    walk: Option<FormedWalkPrograms>,
    converts: Vec<(ConvertForm, Forming<routed_land::Entry>)>,
    /// The compiles running and the points that touch the host holding the
    /// formation between its programs ([`Self::quiet`]).
    formation: Arc<Compiles>,
    /// Whether the executor's device is the host's CPU, whose cores the
    /// compiles run on.
    host: bool,
}

/// A kernel forming on the formation thread.
type Forming<E> = Arc<Pending<Result<NativeKernel<E>, ExecutorCostsError>>>;

/// A value one thread sets once and others wait for.
struct Pending<T> {
    value: std::sync::OnceLock<T>,
    /// The panic of the thread setting it, which panicked first.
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

    /// The value, once set. A defect of the thread setting it (a panic) is
    /// this thread's too.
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
    /// The job's walks are done: no point reads a program begun from here.
    closed: bool,
    /// The panic of the thread forming, which panicked.
    abandoned: Option<seismic::threads::Panic>,
}

impl Compiles {
    fn state(&self) -> std::sync::MutexGuard<'_, CompilesState> {
        self.state.lock().expect("formation lock poisoned")
    }

    /// A program begins to form once nothing holds the formation; `None`
    /// once the job's walks are done ([`Self::close`]): no point could read
    /// it. The returned guard releases the compile on drop (including unwind).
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

    /// Whether the job's walks are done (`Self::close` was called).
    fn is_closed(&self) -> bool {
        self.state().closed
    }

    /// The job's walks are done: no program begins forming from here, so
    /// the formation ends with the compiles running.
    fn close(&self) {
        self.state().closed = true;
        self.changed.notify_all();
    }

    /// Hold the formation once no compile runs: no compile begins while it
    /// is held, and those running end, so the wait is theirs alone.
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

/// A compile running on the formation thread ([`Compiles::begin`]),
/// released as it drops so a panicking worker cannot leak `compiling`.
struct Compiling(Arc<Compiles>);

impl Drop for Compiling {
    fn drop(&mut self) {
        self.0.state().compiling -= 1;
        self.0.changed.notify_all();
    }
}

/// A hold on the formation between its programs ([`Programs::quiet`]),
/// released as it drops.
struct Quiet(Arc<Compiles>);

impl Drop for Quiet {
    fn drop(&mut self) {
        self.0.state().held -= 1;
        self.0.changed.notify_all();
    }
}

impl Programs {
    /// The walk's formed kernels, for callers inside a cost walk.
    fn walk(&self) -> &FormedWalkPrograms {
        self.walk
            .as_ref()
            .expect("a cost walk's Programs holds its walk kernels")
    }

    /// `format`'s program formed for `rows`.
    fn expand(
        &self,
        format: Element,
        rows: Rows,
    ) -> Result<&NativeKernel<dense_expand::Entry>, Unformed<ExecutorCostsError>> {
        let (_, decode, matrix) = self
            .walk()
            .expands
            .iter()
            .find(|(measured, _, _)| *measured == format)
            .expect("every measured format has a program");
        match rows {
            Rows::Decode => self.kernel(decode),
            Rows::Matrix => self.kernel(matrix),
        }
    }

    /// The chain format's `dense_output` formed for the decode line's
    /// 4-row and 8-row points.
    fn decode_line(&self) -> Result<&NativeKernel<dense_output::Entry>, Unformed<ExecutorCostsError>> {
        self.kernel(&self.walk().decode_line)
    }

    /// A formed kernel for a point, waited for however long it takes to
    /// form, or why it failed to ([`Unformed::Never`]). A point that touches
    /// the host, or any on the host's CPU, is then timed with no compile
    /// beside it ([`Self::quiet`]).
    fn kernel<'p, E: Entry>(
        &'p self,
        forming: &'p Forming<E>,
    ) -> Result<&'p NativeKernel<E>, Unformed<ExecutorCostsError>> {
        forming.wait().as_ref().map_err(|error| Unformed::Never(error.clone()))
    }

    /// Whether a point timed here touches the host: it does itself
    /// (`host`), or the executor's device is the host's CPU.
    fn touches_host(&self, host: bool) -> bool {
        host || self.host
    }

    /// Hold the formation between its programs for a point that touches
    /// the host (`host`), or any on the host's own device: once no compile
    /// runs, none starts until the hold is dropped, so the point is timed
    /// with none beside it. The point is begun, so it waits for the compiles
    /// running however long they take: it is timed to its end. No hold for
    /// any other point.
    fn quiet(&self, host: bool) -> Option<Quiet> {
        self.touches_host(host).then(|| self.formation.hold())
    }

    /// Every program not formed yet is never formed: the formation thread
    /// panicked, with `panic`, which every wait for one resumes.
    fn abandon(&self, panic: &seismic::threads::Panic) {
        if let Some(walk) = &self.walk {
            for (_, decode, matrix) in &walk.expands {
                decode.abandon(panic);
                matrix.abandon(panic);
            }
            walk.decode_line.abandon(panic);
            walk.output.abandon(panic);
            walk.dense.abandon(panic);
            walk.affine.abandon(panic);
            walk.copy.abandon(panic);
        }
        for (_, convert) in &self.converts {
            convert.abandon(panic);
        }
        self.formation.abandon(panic);
    }
}

/// How a point is made on a device from the walk's formed kernels, its
/// rotated operands views of the job's backings, when no record holds it:
/// a kernel that did not form can never make it ([`Unformed::Never`]), and
/// anything else that fails (its operands' allocation first) fails it now
/// ([`Unformed::Now`]).
type Build<'b> = dyn FnMut(&seismic::Charges, &Programs, &mut Backings) -> Result<Point, Unformed<ExecutorCostsError>>
    + 'b;

/// Where the walk's timings come from.
trait Times {
    /// What a point no record holds is to these timings ([`Stop::Missing`]).
    type Missing;

    /// Whether its points take parts of a job's time, so the walk forecasts
    /// what the points after each take at least ([`Walk::ahead`]); a
    /// start's derivation from records takes none.
    const MEASURES: bool;

    /// The timing of `spec`'s point: its record, or `build`'s point, made
    /// from `programs` formed on a device, measured there for at most its
    /// `share` of the job or until its median is resolved, and its record
    /// stored.
    fn time(
        &mut self,
        spec: PointSpec,
        programs: &ProgramSet,
        build: &mut Build<'_>,
        share: Share,
    ) -> Result<Timing, Stop<Self::Missing>>;

    /// The timing of `spec`'s point as [`Times::time`] gives it, what its
    /// making adds to the job's backings released once it is timed: a deep
    /// history rung's rotation, which no later point reads.
    fn time_apart(
        &mut self,
        spec: PointSpec,
        programs: &ProgramSet,
        build: &mut Build<'_>,
        share: Share,
    ) -> Result<Timing, Stop<Self::Missing>>;

    /// The walk is done with `route`: no later point lays out along it.
    fn done_with(&mut self, route: NativeKind);
}

/// How a point's reading is forecast, where the walk forecasts it from what
/// it read ([`Walk::forecast`]: a deeper rung from the rungs below, a
/// format's streaming rate and throughput from its pilot, the composition
/// chain from the probe), and what the standing points after it are: its
/// part of the standing points' budget is its own least and an equal part
/// of what the budget leaves beyond theirs ([`Measured::within`]).
#[derive(Clone, Copy, Debug)]
struct Share {
    forecast: Option<Forecast>,
    /// What the walk's points after it are forecast to take at least.
    after: Forecast,
    /// Whether the point is timed on the host's clock or reads host
    /// memory, so a compile running beside it would be timed too: it is
    /// timed only while no program forms ([`Programs::quiet`]).
    host: bool,
    /// Whether this point's median must be bounded ([`Measure::bounded`])
    /// regardless of its share of the budget (e.g. scaling baselines like the
    /// probe and composition chain).
    bounded: bool,
    /// Whether this point is the walk's probe ([`Step::probe`]): holds
    /// background formation of all other ~35-40 kernels until the probe has
    /// compiled uncontended and established the device's sustained clock.
    probe: bool,
}

/// What sampling a point is forecast to take: the seconds of one pass of
/// its calls. Its fewest passes, a lead and a sample, are what it samples
/// at least ([`Measured::least`]); several points' least combines by
/// [`Self::then`]. Its making is no sampling, and takes none of the
/// standing points' budget.
#[derive(Clone, Copy, Debug)]
struct Forecast {
    pass: f64,
}

impl Forecast {
    /// Nothing forecast.
    const NONE: Self = Self { pass: 0. };

    /// What this point and a `later` one sample together at least: their
    /// passes one after another.
    fn then(self, later: Self) -> Self {
        Self { pass: self.pass + later.pass }
    }
}

impl Share {
    /// No forecast, of itself or of the points after it. A point nothing
    /// forecasts (one before the probe, the launch graph's, a figure's other
    /// than the walk's) reserves none of the budget.
    const UNFORECAST: Self = Self {
        forecast: None,
        after: Forecast::NONE,
        host: false,
        bounded: false,
        probe: false,
    };

    /// This share where reading its point is forecast as `forecast`.
    fn forecast(self, forecast: Forecast) -> Self {
        Self { forecast: Some(forecast), ..self }
    }

    /// This share where the standing points after it are forecast as `after`.
    fn before(self, after: Forecast) -> Self {
        Self { after, ..self }
    }

    /// This share of a point that touches the host ([`Self::host`]).
    fn on_host(self) -> Self {
        Self { host: true, ..self }
    }

    /// This share of a point whose median must be bounded ([`Self::bounded`]).
    fn bounded(self) -> Self {
        Self { bounded: true, ..self }
    }

    /// This share of the walk's probe ([`Self::probe`]).
    fn for_probe(self) -> Self {
        Self { probe: true, ..self }
    }
}

/// What a job's caller is told of each point it visits, as soon as it is
/// known: what became of it, preserving structured failures (including
/// [`ExecutorCostsError::capacity_refusal`]).
pub type Visit<'a> = dyn FnMut(PointKey, Outcome<ExecutorCostsError, ExecutorCostsError>) + 'a;

/// `outcome` as a job's caller is told it ([`Visit`]).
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

/// What a point's outcome gives the walk: its timing, or why it has none.
fn timed<M>(outcome: &Outcome<CallError, ExecutorCostsError>) -> Result<Timing, Stop<M>> {
    match outcome {
        Outcome::Loaded(record) => self::outcome(record),
        Outcome::Measured(timing) => Ok(*timing),
        Outcome::Skipped(reason) => Err(unobtainable(reason)),
        Outcome::Unformed(error) | Outcome::Unmade(error) => {
            if error.is_device_lost() {
                Err(Stop::DeviceLost(error.clone()))
            } else {
                Err(Stop::Point(error.clone()))
            }
        }
        Outcome::Failed(error) => {
            let wrapped = failed("timing a point")(error);
            if error.is_device_lost() {
                Err(Stop::DeviceLost(wrapped))
            } else {
                Err(Stop::Point(wrapped))
            }
        }
        Outcome::Expired => Err(Stop::Expired),
        Outcome::Store(error) => Err(Stop::Point(failed("a measurement record")(error))),
    }
}

/// The records of one executor, keyed by its identity.
struct Records<'a> {
    executor: Identity,
    store: &'a dyn RecordStore<PointKey>,
}

impl Records<'_> {
    fn key(&self, spec: PointSpec) -> PointKey {
        PointKey {
            subject: seismic::PointSubject::executor(&self.executor),
            kernels: spec.kernels,
            configuration: spec.configuration,
            point: spec.point,
        }
    }

    /// The point's recorded outcome: its timing, or why it is unobtainable;
    /// none when it was never attempted to its end.
    fn load<M>(&self, key: &PointKey) -> Result<Option<Record>, Stop<M>> {
        self.store
            .load(key)
            .map_err(|error| Stop::Failed(failed("a measurement record")(&error)))
    }
}

/// What a record gives the walk: its timing, or the point unobtainable.
fn outcome<M>(record: &Record) -> Result<Timing, Stop<M>> {
    match record {
        Record::Measured(timing) => Ok(*timing),
        Record::Unobtainable { reason } => Err(unobtainable(reason)),
    }
}

fn unobtainable<M>(reason: &Reason) -> Stop<M> {
    Stop::Point(ExecutorCostsError::new(reason.as_str().to_owned()))
}

/// The records alone, and every one the walk read: a start's derivation,
/// which measures nothing.
struct Retraced<'a> {
    records: Records<'a>,
    read: Vec<(PointKey, Record)>,
}

impl Times for Retraced<'_> {
    type Missing = PointKey;

    const MEASURES: bool = false;

    fn time(
        &mut self,
        spec: PointSpec,
        _: &ProgramSet,
        _: &mut Build<'_>,
        _: Share,
    ) -> Result<Timing, Stop<PointKey>> {
        let key = self.records.key(spec);
        match self.records.load(&key)? {
            Some(record) => {
                let timing = outcome(&record);
                self.read.push((key, record));
                timing
            }
            None => Err(Stop::Missing(key)),
        }
    }

    fn time_apart(
        &mut self,
        spec: PointSpec,
        programs: &ProgramSet,
        build: &mut Build<'_>,
        share: Share,
    ) -> Result<Timing, Stop<PointKey>> {
        self.time(spec, programs, build, share)
    }

    /// Records alone hold nothing along a route.
    fn done_with(&mut self, _: NativeKind) {}
}

/// The job's timings: each point's record, or measured through the
/// measurer, which stores its record.
struct Measured<'a, 'd> {
    records: Records<'a>,
    measurer: &'a mut Measurer,
    device: &'d Device,
    /// What its points' operands and calls allocate through: the job's
    /// ([`requests::measure`](super::requests::measure)), borrowed for the
    /// job alone.
    charges: &'d seismic::Charges,
    attempting: &'a mut dyn FnMut(&PointKey) -> Attempt,
    /// The job's programs (walk programs when the job walks costs, plus every
    /// convert launch it measures), formed on the first point no record holds.
    program_set: ProgramSet,
    /// The job's kernels, formed before the first point no record holds: a
    /// job whose points are all stored forms nothing.
    programs: std::cell::OnceCell<Formed>,
    /// The storage every point's rotated operands view, allocated as the
    /// first points that need it are made.
    backings: Backings,
    /// Told of every point visited, in order, with what became of it, as
    /// soon as it is known.
    visit: &'a mut Visit<'a>,
    /// When the job begins no more points.
    deadlines: JobDeadlines,
    /// The seconds the standing points have sampled so far, of their
    /// [`MEASUREMENT_SECONDS`]: each point's from its work made to its end
    /// ([`Self::tell`]). Its making, its kernels' forming and whatever its
    /// host did before it are no sampling, and take none of the budget.
    sampled: f64,
    /// Whose points the job is visiting, in the order its requests are
    /// measured ([`super::requests::measure`]), and how many of theirs it
    /// has still to visit, its own next among them: each samples for its
    /// part of their time left ([`Self::within`]). A point that ends before
    /// its part passes the rest to the points after it, and one that takes
    /// longer (its fewest samples longer than its part) takes it from them.
    whose: Whose,
    left: usize,
    /// Whether the request's points are sampled to the fewest samples that
    /// bound their medians whatever their part of the time ([`Walks::bounded`]).
    bounded: bool,
    /// What the standing points after the next are forecast to take at
    /// least, as the walk forecast them at its latest point: a walk's point
    /// gives its own, and a standing point between the walk's parts, which
    /// no walk forecasts, keeps the latest, as the walk's later points
    /// still follow it.
    ahead: Forecast,
    /// Whether any point in this job observed a terminal `ExecutionError::DeviceLost`:
    /// once set, no further points or requests in this job are attempted on the dead device.
    device_lost: bool,
}

/// Whose points a job visits ([`super::requests::measure`]): assessment's
/// standing points first, their samples sharing [`MEASUREMENT_SECONDS`] of
/// sampling whatever time the job is given; then the loads', their samples
/// sharing what is left of the job's time, each an equal part. Either
/// begins until the job's time ends ([`JobDeadlines`]), and what it does
/// not reach is the next job's.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Whose {
    Standing,
    Loads,
}

impl Measured<'_, '_> {
    /// When the job begins no more points ([`JobDeadlines::ends`]): a point
    /// reached by then is begun and timed to its end, whatever its host's
    /// load made of the time before it, and one reached after is left
    /// unrecorded for the next job, which resumes from the records stored.
    fn ends(&self) -> std::time::Instant {
        self.deadlines.ends()
    }

    /// The fewest seconds sampling a point forecast as `forecast` takes: a
    /// lead and one sample.
    fn least(forecast: Forecast) -> f64 {
        2. * forecast.pass
    }

    /// How the next point, forecast to sample `own` seconds at least, is
    /// sampled in its part of its time left: a standing point's is its own
    /// least and an equal part, of the standing points left, of what their
    /// budget's sampling leaves ([`Self::sampled`]) beyond it and beyond
    /// what the standing points after it are forecast to sample at least
    /// ([`Self::ahead`]); a load's the job's time left over the loads'
    /// points left. Until its median is resolved or its part is spent, at
    /// least one sample, each covering at least tuning's least device time
    /// (which sets its repetitions: tuning's, the one owner). A part spent
    /// takes the point's samples down to one, never the point.
    fn within(&self, own: f64, bounded: bool) -> Measure {
        let left = self.left.max(1) as f64;
        let seconds = match self.whose {
            Whose::Standing => own + (MEASUREMENT_SECONDS - self.sampled - own - Self::least(self.ahead)).max(0.) / left,
            Whose::Loads => self.deadlines.remaining().as_secs_f64() / left,
        };
        let measure = Measure {
            stop: seismic::measure::Stop::Floor {
                error_rate: crate::SEARCH_SETTINGS.error_rate,
                seconds,
                floor: std::num::NonZeroUsize::new(MIN_MEDIAN_SAMPLES).expect("MIN_MEDIAN_SAMPLES is non-zero"),
            },
            min_sample_seconds: crate::MIN_SAMPLE_SECONDS,
        };
        if self.bounded || bounded {
            measure.bounded()
        } else {
            measure
        }
    }

    /// Visit the next point, forecast to take `own` seconds at least: how it
    /// is sampled ([`Self::within`]) and when the job begins no more points
    /// ([`Self::ends`]), counted off the points left.
    fn next(&mut self, own: f64, bounded: bool) -> (Measure, std::time::Instant) {
        let visit = (self.within(own, bounded), self.ends());
        self.left = self.left.saturating_sub(1);
        visit
    }

    /// Tell the job's caller what became of the point `key` begun at
    /// `began`, its work made at `made` (none where it was not), charging a
    /// standing point's sampling from then to its budget ([`Self::sampled`]),
    /// and trace one the job spent its time on: its wall seconds, those it
    /// sampled, its samples, and how it ended (resolved, its part of the
    /// time spent first, or otherwise), so a run reads how the job's time
    /// was split.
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
        let spent = match &outcome {
            Outcome::Loaded(_) => None,
            Outcome::Measured(timing) if timing.resolved() => Some((timing.samples, "resolved")),
            Outcome::Measured(timing) => Some((timing.samples, "capped")),
            Outcome::Skipped(_) | Outcome::Unformed(_) => Some((0, "unobtainable")),
            Outcome::Unmade(_) | Outcome::Failed(_) | Outcome::Store(_) => Some((0, "failed")),
            Outcome::Expired => Some((0, "expired")),
        };
        if let Some((samples, ended)) = spent {
            tracing::info!(
                whose = ?self.whose,
                configuration = ?key.configuration,
                point = ?key.point,
                seconds = began.elapsed().as_secs_f64(),
                sampled,
                samples,
                ended,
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

impl Times for Measured<'_, '_> {
    /// Every point is timed where no record holds it.
    type Missing = std::convert::Infallible;

    const MEASURES: bool = true;

    fn time(
        &mut self,
        spec: PointSpec,
        _programs: &ProgramSet,
        build: &mut Build<'_>,
        share: Share,
    ) -> Result<Timing, Stop<Self::Missing>> {
        assert_eq!(self.whose, Whose::Standing, "only assessment's standing requests walk the costs");
        let key = self.records.key(spec);
        let began = std::time::Instant::now();
        self.ahead = share.after;
        let (how, ends) = self.next(share.forecast.map_or(0., Self::least), share.bounded);
        // The point is made only when no record holds it and the host
        // attempts it, so a stored or skipped point is never made. Every
        // program is formed, all at once, when the first point no record
        // holds is reached, before the host records its attempt: a compile
        // that fails or ends the job is no point's.
        let (device, charges) = (self.device, self.charges);
        let program_set = &self.program_set;
        let formed = &self.programs;
        let backings = &mut self.backings;
        let host = &mut *self.attempting;
        // A point that touches the host, or any on the host's own device, is
        // timed while no program forms beside it and no backing is being
        // released: once it is made, the releases begun end, and the
        // formation is held once its own kernels are formed, until it is
        // timed. The walk's probe holds background formation of the remaining
        // kernels even before its own kernel finishes forming, so it compiles
        // uncontended and establishes the sustained clock without starving
        // behind ~35-40 unrelated compiles.
        let quiet = std::cell::RefCell::new(None);
        let mut made = None;
        let mut outcomes = self.measurer.measure_all(
            vec![(key, || {
                let formed = &formed.get_or_init(|| program_set.form(device)).programs;
                let point = build(charges, formed, backings)?;
                if formed.touches_host(share.host) {
                    backings.settle();
                }
                if quiet.borrow().is_none() {
                    *quiet.borrow_mut() = formed.quiet(share.host);
                }
                made = Some(std::time::Instant::now());
                Ok(point)
            })],
            &how,
            seismic::measure::Deadline::new(Some(ends)),
            self.records.store,
            &mut |key| {
                let formed = &formed.get_or_init(|| program_set.form(device)).programs;
                if share.probe {
                    *quiet.borrow_mut() = Some(formed.formation.hold());
                }
                host(key)
            },
        );
        drop(quiet);
        let (key, outcome) = outcomes.pop().expect("one point is measured");
        let result = timed(&outcome);
        self.tell(key, outcome, began, made);
        if matches!(result, Err(Stop::DeviceLost(_))) {
            return result;
        }
        // The next point reads zeros where this one wrote.
        if let Err(error) = self.backings.restore() {
            if error.is_device_lost() {
                self.device_lost = true;
                return Err(Stop::DeviceLost(error));
            }
            return Err(Stop::Failed(error));
        }
        result
    }

    fn time_apart(
        &mut self,
        spec: PointSpec,
        programs: &ProgramSet,
        build: &mut Build<'_>,
        share: Share,
    ) -> Result<Timing, Stop<Self::Missing>> {
        let held = self.backings.held();
        let timed = self.time(spec, programs, build, share);
        self.backings.release_to(&held);
        timed
    }

    fn done_with(&mut self, route: NativeKind) {
        self.backings.release_route(route);
    }
}

/// The largest cache that can serve the executor's storage: its device's
/// reported cache, at least [`UNREPORTED_CACHE`], the floor for the
/// memory-side caches no API reports. A host CPU's last-level caches as
/// Linux or Windows reports them (every instance the executor's cores share,
/// summed) are its largest, and stand alone: a rotation over four times them
/// reads what one over 256 MiB does (on a 4-vCPU EPYC 7763 of 32 MiB, every
/// weight rate within run-to-run spread over 128 MiB and over 1 GiB,
/// 2026-10-21), in an eighth of the time, which on a CPU, whose kernels read
/// a gigabyte in up to 1.5 s, is most of its job. macOS reports an Apple
/// CPU's L2, behind which its system-level cache sits.
pub(super) fn largest_cache(topology: &DeviceTopology, executor: &Executor) -> u64 {
    cache_bound(
        topology
            .physical_device(executor.physical())
            .expect("an executor's device is of its revision"),
    )
}

/// The largest cache that can serve host memory ([`largest_cache`]'s, of the
/// host's own physical device): what a sweep of host memory is sized beyond
/// ([`super::streaming_costs::MemoryCosts`]).
pub(super) fn host_cache(topology: &DeviceTopology) -> u64 {
    cache_bound(topology.host_device())
}

fn cache_bound(physical: &seismic::PhysicalDevice) -> u64 {
    let cache = physical.cache();
    if cache.is_last_level {
        cache.bytes
    } else {
        cache.bytes.max(UNREPORTED_CACHE)
    }
}

/// The argument sets a rotation of calls each reading `bytes` takes so that
/// its bytes span [`CACHE_MULTIPLE`] times `cache`: at least two, so no call
/// reads the bytes the call before it read (a CPU's f32 projection, one set
/// of 134 MB over a 128 MiB span, read 15% faster than over two).
pub(super) fn rotation_sets(cache: u64, bytes: u64) -> u64 {
    (CACHE_MULTIPLE * cache).div_ceil(bytes.max(1)).max(2)
}

/// One allocation route of the executor's placements, and how an operand
/// is allocated along it: in the first storage kind whose placement names
/// it, confined to the route's kind ([`Device::in_kind`]). A route is one
/// of the executor's kinds (`seismic::NativeKind`), whose memory every path
/// it is charged along allocates, so one rate is measured per route.
struct Route {
    route: NativeKind,
    storage: Storage,
    /// The placement's paths along the route: which store holds it is read
    /// from them.
    along: Vec<AccessPathId>,
    /// Static capacity of this route when confined to `route`'s kind
    /// ([`kind_capacity`]): what a rotation along it may size against.
    capacity: u64,
}

/// Static capacity along `paths`: the sum of each path's bounded grant (or
/// store capacity where ungranted). On unified GPUs with a BIOS carve-out
/// (`host_class_paths`), `DeviceMemory` (dedicated carve-out) and `HostRam`
/// (shared beyond dedicated) are additive partitions of the executor's unified
/// capacity, never concurrent bottlenecks.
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
            path.grant().map_or(store, |grant| grant.bytes.value.min(store))
        })
        .fold(0u64, u64::saturating_add)
}

/// Static capacity of `kind` when allocations are confined to it: the capacity
/// along its access paths, capped by the kind's own backing Vulkan heap size
/// when `kind` lies on a specific heap (`KindMemory::Heap`).
fn kind_capacity(topology: &DeviceTopology, kind: &seismic::Kind) -> u64 {
    let along = along_capacity(topology, kind.paths());
    match kind.memory() {
        seismic::KindMemory::Heap { bytes, .. } => along.min(bytes),
        seismic::KindMemory::DeviceMemory | seismic::KindMemory::HostRam => along,
    }
}

/// The kinds of `storage`'s placement an operand can be allocated along,
/// in order: a kind every path of which an earlier one of the placement is
/// charged along is no route of its own, as its memory is measured along
/// those paths already. When multiple kinds in the placement cover the exact
/// same paths (as on multi-heap unified Vulkan GPUs where a small BIOS
/// `DEVICE_LOCAL` carve-out spills into a larger shared heap), keep the kind
/// with the largest static capacity (ties preserving placement order, i.e.
/// `DEVICE_LOCAL` first when equal or larger) so confined measurements never
/// trap rotations on a small carve-out heap that cannot hold them or real
/// model weights (Issue #539).
fn routes_of<'a>(topology: &'a DeviceTopology, executor: &Executor, storage: Storage) -> Vec<&'a seismic::Kind> {
    let mut reached: Vec<AccessPathId> = Vec::new();
    let mut routes: Vec<&'a seismic::Kind> = Vec::new();
    for id in executor.placement(contract(storage)) {
        let kind = topology.kind(*id).expect("a placement's kinds belong to its topology");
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

/// Every route of an executor's placements, each with the storage kind
/// whose placement reaches it first: device storage's first route, where
/// the figures not of a route are measured, and the others.
struct Routes {
    device: Route,
    others: Vec<Route>,
}

impl Routes {
    /// Every route, device storage's first.
    fn iter(&self) -> impl Iterator<Item = &Route> {
        std::iter::once(&self.device).chain(&self.others)
    }
}

impl Route {
    /// The route of `kind`, one of `storage`'s placement: in `storage`,
    /// confined to `kind`.
    fn of(topology: &DeviceTopology, storage: Storage, kind: &seismic::Kind) -> Self {
        Self {
            route: kind.native(),
            storage,
            along: kind.paths().to_vec(),
            capacity: kind_capacity(topology, kind),
        }
    }

    /// Every route of `executor`'s placements, and each kind's placement as
    /// its routes.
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
            device: Self::of(
                topology,
                Storage::Device,
                routes_of(topology, executor, Storage::Device)[0],
            ),
            others: Vec::new(),
        };
        for storage in Storage::ALL {
            for kind in routes_of(topology, executor, storage) {
                if !routes.iter().any(|known| known.route == kind.native()) {
                    routes.others.push(Self::of(topology, storage, kind));
                }
            }
        }
        Ok((routes, placements))
    }

    /// The point entries naming where a point's operands lie.
    fn point(&self) -> [(&'static str, u64); 2] {
        [
            ("storage", self.storage as u64),
            ("route", u64::from(self.route.id)),
        ]
    }

    /// `allocate`'s tensors, allocated through `charges` confined to the
    /// route's kind ([`seismic::Charges::confined`]): every allocation
    /// through them, their record tables included, lands in that kind and
    /// lies along its paths, or is refused.
    fn place(
        &self,
        charges: &seismic::Charges,
        allocate: impl FnOnce(&seismic::Charges) -> Result<Vec<Tensor>, ExecutorCostsError>,
    ) -> Result<Vec<Tensor>, ExecutorCostsError> {
        allocate(&charges.confined(self.route))
    }

    /// A zero-filled tensor of the route's storage kind.
    fn zeros(
        &self,
        charges: &seismic::Charges,
        element: Element,
        extents: &[u64],
    ) -> Result<Tensor, seismic::TensorError> {
        match self.storage {
            Storage::Device => Tensor::zeros(charges, element, extents),
            Storage::Upload => Tensor::upload(charges, element, extents),
            Storage::Host => Tensor::shared(charges, element, extents),
        }
    }
}

/// One rotated operand of a point: `count` tensors (one per argument set)
/// of `element` and `extents`, each starting at a multiple of `alignment`
/// in its allocation.
#[derive(Clone)]
struct Operand {
    element: Element,
    extents: Vec<u64>,
    count: u64,
    alignment: u64,
}

impl Operand {
    /// `count` tensors of `element` and `extents` at their canonical
    /// layout's alignment.
    fn canonical(
        element: Element,
        extents: &[u64],
        count: u64,
    ) -> Result<Self, ExecutorCostsError> {
        let (_, alignment) = Tensor::canonical_layout(element, extents)
            .map_err(|cause| failed("rotated operand")(&cause))?;
        Ok(Self {
            element,
            extents: extents.to_vec(),
            count,
            alignment,
        })
    }

    /// The bytes of one of its tensors.
    fn bytes(&self) -> Result<u64, ExecutorCostsError> {
        Tensor::canonical_layout(self.element, &self.extents)
            .map(|(bytes, _)| bytes)
            .map_err(|cause| failed("rotated operand")(&cause))
    }
}

/// The zero-filled storage every rotated operand of the job's points views,
/// per route: allocations of at most the executor's largest, each placed
/// along its route, appended only where a point lays out more than they
/// hold. They hold the most any point has laid out, each byte zero-filled
/// once a job, and a job whose points are all stored allocates none. A
/// point's operands lie one after another from their start, so its
/// argument sets span distinct bytes, as many as its rotation counts. A
/// decode attention call appends its row's key and value into its history,
/// whose encoding of the zero row is not all zero bytes (its rotated key is
/// -0 at angles of negative cosine, which the dense key plane holds and an
/// affine group's zero point can take; read as an f32 weight, a -0 bf16 can
/// be a subnormal's low half), so the rows a point writes are restored to
/// zeros once it is timed ([`Self::restore`]) and every point reads zeros.
#[derive(Default)]
struct Backings {
    routes: Vec<(NativeKind, Vec<Tensor>)>,
    /// The routes the walk is done with, dropped on a thread of their own
    /// while it goes on ([`Self::release_route`]).
    released: Releaser,
    /// The views of the backings the points made since the last restore
    /// write.
    written: Vec<Tensor>,
}

/// The releases of the backings of routes a walk is done with, each
/// dropped on a thread of its own, so it (unpinning host memory takes a
/// GB10 about 0.3 s a GiB, 2026-11-07) runs beside the walk's later device
/// points instead of after its last. Host memory and the host's clock are
/// timed with no release beside them, as with no compile: a point that
/// touches the host waits for every release begun before it is timed
/// ([`Self::settle`]), and so does the walk's end, so no point after the
/// walk is timed beside one. Dropping it settles too: no release outlives
/// the job that made it, and none is driving the device as an in-process
/// caller tears down.
#[derive(Default)]
struct Releaser(Vec<std::thread::JoinHandle<()>>);

impl Releaser {
    fn release(&mut self, allocations: Vec<Tensor>) {
        let thread = seismic::threads::spawn("measurement-release", move || drop(allocations))
        .expect("the host starts a release thread");
        self.0.push(thread);
    }

    /// Wait for every release begun.
    fn settle(&mut self) {
        for thread in self.0.drain(..) {
            thread.join().expect("a release thread ends by returning");
        }
    }
}

impl Drop for Releaser {
    fn drop(&mut self) {
        self.settle();
    }
}

/// Maximum target size for one multi-tensor backing allocation in
/// [`Backings::lay_out`] when no individual operand exceeds it (256 MiB):
/// splitting a 1 GiB rotation into 256 MiB chunks avoids requesting a single
/// 1+ GiB contiguous `VkBuffer` / `VkDeviceMemory` allocation on fragmented
/// WDDM shared heaps while keeping the backing count tiny (4 buffers for a
/// 1 GiB rotation, far below Metal's residency limits) and never splitting a
/// single operand larger than 256 MiB.
const BACKING_CHUNK_BYTES: u64 = 256 << 20;

/// Exact byte length of a new backing chunk starting at the first element of
/// `tensors` (each `(bytes, alignment)`), packing as many consecutive tensors
/// as fit within `chunk` with zero trailing slack.
fn next_backing_size(tensors: &[(u64, u64)], chunk: u64) -> u64 {
    let mut size = 0u64;
    for &(bytes, alignment) in tensors {
        let start = size.next_multiple_of(alignment);
        let next = start.saturating_add(bytes);
        if next > chunk {
            break;
        }
        size = next;
    }
    size
}

impl Backings {
    /// Release `route`'s backing, which no later point of the walk lays out
    /// along, on the release thread ([`Releaser`]).
    fn release_route(&mut self, route: NativeKind) {
        if let Some(index) = self.routes.iter().position(|(known, _)| *known == route) {
            let (_, allocations) = self.routes.remove(index);
            self.released.release(allocations);
        }
    }

    /// Wait for every route's release begun ([`Releaser::settle`]).
    fn settle(&mut self) {
        self.released.settle();
    }

    /// How many allocations each route's backing holds.
    fn held(&self) -> Vec<usize> {
        self.routes
            .iter()
            .map(|(_, allocations)| allocations.len())
            .collect()
    }

    /// Release every allocation beyond those `held` counted, once the views
    /// of them are restored and gone.
    fn release_to(&mut self, held: &[usize]) {
        self.routes.truncate(held.len());
        for ((_, allocations), &kept) in self.routes.iter_mut().zip(held) {
            allocations.truncate(kept);
        }
    }

    /// Note that the point being made writes `views`.
    fn writes(&mut self, views: impl IntoIterator<Item = Tensor>) {
        self.written.extend(views);
    }

    /// Every view written since the last restore filled with zeros again.
    fn restore(&mut self) -> Result<(), ExecutorCostsError> {
        let error = failed("restoring the rotated operands");
        for mut view in self.written.drain(..) {
            let (bytes, _) = Tensor::canonical_layout(view.element(), view.extents())
                .map_err(|cause| error(&cause))?;
            view.write_from_host(&vec![0; bytes as usize])
                .map_err(|cause| error(&cause))?;
        }
        Ok(())
    }

    /// `operands`' tensors, in order, laid out from the start of `route`'s
    /// backing, which is first extended along it by what they need beyond
    /// it.
    fn lay_out<const N: usize>(
        &mut self,
        charges: &seismic::Charges,
        route: &Route,
        operands: [Operand; N],
    ) -> Result<[Vec<Tensor>; N], ExecutorCostsError> {
        let error = failed("rotated operands");
        let largest = charges.device().info().limits().max_allocation.bytes();
        let index = match self
            .routes
            .iter()
            .position(|(known, _)| *known == route.route)
        {
            Some(index) => index,
            None => {
                self.routes.push((route.route, Vec::new()));
                self.routes.len() - 1
            }
        };
        let backing = &mut self.routes[index].1;
        let mut tensors = Vec::new();
        let mut max_operand = 0u64;
        for operand in &operands {
            let bytes = operand.bytes()?;
            if bytes > largest {
                return Err(ExecutorCostsError::new(format!(
                    "a rotated operand of {bytes} bytes exceeds the largest allocation"
                )));
            }
            max_operand = max_operand.max(bytes);
            tensors.extend((0..operand.count).map(|_| (bytes, operand.alignment)));
        }
        let chunk = largest.min(BACKING_CHUNK_BYTES.max(max_operand));
        // Each tensor at the next multiple of its alignment in the current
        // allocation, else at the start of the next; past the backing's
        // last, a new chunk holds as many consecutive remaining tensors as fit
        // within `chunk`.
        let mut sizes = backing.iter().map(Tensor::byte_len).collect::<Vec<_>>();
        let mut placed = Vec::with_capacity(tensors.len());
        let (mut allocation, mut end) = (0, 0u64);
        for (position, &(bytes, alignment)) in tensors.iter().enumerate() {
            loop {
                if allocation == sizes.len() {
                    sizes.push(next_backing_size(&tensors[position..], chunk));
                }
                let start = end.next_multiple_of(alignment);
                if start + bytes <= sizes[allocation] {
                    placed.push((allocation, start));
                    end = start + bytes;
                    break;
                }
                allocation += 1;
                end = 0;
            }
        }
        let added = sizes[backing.len()..].to_vec();
        if !added.is_empty() {
            backing.extend(route.place(charges, |confined| {
                added
                    .iter()
                    .map(|&bytes| {
                        route
                            .zeros(confined, Element::bool(), &[bytes])
                            .map_err(|cause| error(&cause))
                    })
                    .collect()
            })?);
        }
        let mut placed = placed.into_iter();
        let views = operands
            .iter()
            .map(|operand| {
                (0..operand.count)
                    .map(|_| {
                        let (allocation, offset) =
                            placed.next().expect("every tensor laid out is placed");
                        backing[allocation]
                            .region(operand.element, &operand.extents, offset)
                            .map_err(|cause| error(&cause))
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(views
            .try_into()
            .unwrap_or_else(|_| unreachable!("one view list per operand")))
    }
}

/// The arguments of one `dense_expand` call over `rows` rows of F
/// `features`, its weights along one route.
struct ExpandCase {
    residual: Tensor,
    norm: Tensor,
    gate: Tensor,
    up: Tensor,
    out_rows: Tensor,
    scale: Tensor,
    bound: Tensor,
    /// No clamp: the host port `[0, LB]` at LB = 0.
    glu_limit: Tensor,
    rht: Tensor,
}

impl ExpandCase {
    /// The rotated operands of `sets` argument sets at F `features`: each
    /// set's gate weights, then each set's up weights.
    fn operands(
        weight: Element,
        features: u64,
        sets: u64,
    ) -> Result<[Operand; 2], ExecutorCostsError> {
        let weights = Operand::canonical(weight, &[features, HIDDEN], sets)?;
        Ok([weights.clone(), weights])
    }

    /// `sets` argument sets, each with weights of its own along `route`;
    /// the rows and the constants are one set's for all.
    fn new(
        charges: &seismic::Charges,
        backings: &mut Backings,
        weight: Element,
        route: &Route,
        rows: u64,
        features: u64,
        sets: u64,
    ) -> Result<Vec<Self>, ExecutorCostsError> {
        let [gates, ups] =
            backings.lay_out(charges, route, Self::operands(weight, features, sets)?)?;
        Self::over(charges, weight, rows, gates, ups)
    }

    /// One argument set per gate and up weight of `gates` and `ups`.
    fn over(
        charges: &seismic::Charges,
        weight: Element,
        rows: u64,
        gates: Vec<Tensor>,
        ups: Vec<Tensor>,
    ) -> Result<Vec<Self>, ExecutorCostsError> {
        let error = failed("dense_expand arguments");
        let zeros = |element, extents: &[u64]| {
            Tensor::zeros(charges, element, extents).map_err(|cause| error(&cause))
        };
        let residual = zeros(Element::f32(), &[rows, HIDDEN])?;
        let norm = zeros(Element::f32(), &[HIDDEN])?;
        let out_rows = every_row(charges, rows)?;
        let scale = zeros(Element::f32(), &[0])?;
        let bound = zeros(Element::f32(), &[bound_extent(weight)])?;
        let glu_limit = zeros(Element::i32(), &[0, GluLimit::word(None)])?;
        let rht = zeros(Element::i32(), &[0, 0])?;
        Ok(gates
            .into_iter()
            .zip(ups)
            .map(|(gate, up)| Self {
                residual: residual.clone(),
                norm: norm.clone(),
                gate,
                up,
                out_rows: out_rows.clone(),
                scale: scale.clone(),
                bound: bound.clone(),
                glu_limit: glu_limit.clone(),
                rht: rht.clone(),
            })
            .collect())
    }

    fn args(&mut self) -> dense_expand::Args<'_> {
        dense_expand::Args {
            residual: &self.residual,
            norm: &self.norm,
            gate_weight: &self.gate,
            up_weight: &self.up,
            out_rows: &self.out_rows,
            eps: 1e-6,
            activation: 0,
            gate_scale: &self.scale,
            up_scale: &self.scale,
            gate_bound: &self.bound,
            up_bound: &self.bound,
            glu_limit: &self.glu_limit,
            rht: &self.rht,
        }
    }
}

/// The arguments of one `dense_output` call over `rows` rows of F `features`,
/// its down weight along one route.
struct OutputCase {
    residual: Tensor,
    inject: Tensor,
    product: Tensor,
    down: Tensor,
    out_rows: Tensor,
    scale: Tensor,
    bound: Tensor,
}

impl OutputCase {
    /// `sets` argument sets, each with a down weight of its own along `route`;
    /// the rows and the constants are one set's for all.
    fn new(
        charges: &seismic::Charges,
        backings: &mut Backings,
        weight: Element,
        route: &Route,
        rows: u64,
        features: u64,
        sets: u64,
    ) -> Result<Vec<Self>, ExecutorCostsError> {
        let [downs] = backings.lay_out(
            charges,
            route,
            [Operand::canonical(weight, &[HIDDEN, features], sets)?],
        )?;
        let error = failed("dense_output arguments");
        let zeros = |element, extents: &[u64]| {
            Tensor::zeros(charges, element, extents).map_err(|cause| error(&cause))
        };
        let residual = zeros(Element::f32(), &[rows, HIDDEN])?;
        let inject = zeros(Element::f32(), &[rows, 0])?;
        let product = zeros(Element::bf16(), &[rows, features])?;
        let out_rows = every_row(charges, rows)?;
        let scale = zeros(Element::f32(), &[0])?;
        let bound = zeros(Element::f32(), &[bound_extent(weight)])?;
        Ok(downs
            .into_iter()
            .map(|down| Self {
                residual: residual.clone(),
                inject: inject.clone(),
                product: product.clone(),
                down,
                out_rows: out_rows.clone(),
                scale: scale.clone(),
                bound: bound.clone(),
            })
            .collect())
    }

    fn args(&mut self) -> dense_output::Args<'_> {
        dense_output::Args {
            residual: &self.residual,
            inject: &self.inject,
            product: &self.product,
            down_weight: &self.down,
            out_rows: &self.out_rows,
            down_scale: &self.scale,
            down_bound: &self.bound,
        }
    }
}

/// The identity row table of `rows` rows: every row advances.
fn every_row(charges: &seismic::Charges, rows: u64) -> Result<Tensor, ExecutorCostsError> {
    let table = (0..rows as i32)
        .flat_map(i32::to_le_bytes)
        .collect::<Vec<_>>();
    Tensor::from_host(charges, Element::i32(), &[rows], &table)
        .map_err(|cause| failed("row table")(&cause))
}

/// A weight's packing bound extent as a load plans it
/// (`planning::weights::packing_bound`): one value per run of the columns
/// sharing a scale, in the layout the packed forms read; else none.
fn bound_extent(weight: Element) -> u64 {
    crate::planning::packing_run(weight).map_or(0, |run| HIDDEN / run)
}

/// `dense_expand` over `weight` weights at F `features`.
fn expand(weight: Element, features: u64) -> Formation<dense_expand::Entry> {
    let bound = bound_extent(weight);
    Formation::new(
        dense_expand::native_entry_with(dense_expand::Elements {
            NW: Element::f32(),
            GW: weight,
            UW: weight,
            A: Element::bf16(),
        }),
        &[
            ("H", HIDDEN),
            ("PT", 1),
            ("NM", HIDDEN),
            ("F", features),
            ("GS", 0),
            ("US", 0),
            ("GB", bound),
            ("UB", bound),
            ("LB", GluLimit::word(None)),
            ("RHT", 0),
        ],
    )
}

/// The bytes of both of one `dense_expand` call's weights at F `features`.
fn expand_weight_bytes(weight: Element, features: u64) -> Result<u64, ExecutorCostsError> {
    weight
        .canonical_byte_len(&[features, HIDDEN])
        .map(|bytes| 2 * bytes)
        .map_err(|error| failed("dense_expand weights")(&error))
}

/// The FLOPs per second of `format`'s decode projection at one row at its
/// weight rate `rate`: a multiply and an add per weight of its gate and up
/// projections in one call's time at the rate.
fn one_row_flops(format: Element, rate: &WeightRate) -> f64 {
    2.0 * 2.0 * (rate.features * HIDDEN) as f64 / call_seconds(format, rate)
}

/// The seconds of one `dense_expand` call of `format` at one row at its
/// weight rate `rate`: its weights' bytes at the rate.
fn call_seconds(format: Element, rate: &WeightRate) -> f64 {
    let bytes = expand_weight_bytes(format, rate.features)
        .expect("a format whose rate was read has weights of its F");
    bytes as f64 / rate.bytes_per_second.value
}

/// The arguments of one decode attention call of one sequence at `depth`
/// tokens of history in one layout: one row that appends its key and value
/// and reads every token before it.
struct AttendCase {
    query: Tensor,
    gate: Tensor,
    key: Tensor,
    value: Tensor,
    norms: Tensor,
    /// No sinks (`SK = 0`).
    sinks: Tensor,
    /// Half-split leading rotary pairs, no output rotary, own values
    /// (`RA = RT = RO = VK = 0`), and for the dense entry no key rounding
    /// (`KR = 0`, `dense_form`).
    form: Tensor,
    dense_form: Tensor,
    /// The dense entry's index-list source: no picks (`[1, 0]`) of no plane
    /// rows (`[0, KV, W]`).
    selected_rows: Tensor,
    selected: Tensor,
    rotary_components: Tensor,
    rotary_frequencies: Tensor,
    rotary_amplitudes: Tensor,
    coordinates: Tensor,
    visible: Tensor,
    fresh: Tensor,
    destinations: Tensor,
    /// The slab store the history lives in, as the engine's history store
    /// holds it: the kernels address history through its slab tables.
    _history: SlabTensor,
    /// The layout's history planes, in its plane order: the store's
    /// logical regions.
    planes: Vec<Tensor>,
    slab_rows: u32,
}

/// The rotation of the reference attention (Qwen3.5-9B's interleaved
/// rotary over 64 of its columns).
fn rotary() -> Rotary {
    Rotary::Interleaved {
        width: 2 * ROTARY_PAIRS,
        base: 10_000_000.0,
        sections: vec![ROTARY_PAIRS],
        axis_pattern: vec![0],
    }
}

/// The plane elements and widths per head of `layout`'s history: dense
/// keys and values in the activation dtype, or each affine codec plane.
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

/// The bytes of `layout`'s largest history plane of one sequence at
/// `depth` tokens: its slab of `depth` + 1 rows, which one allocation
/// holds.
fn largest_plane(layout: KvCodec, depth: u64) -> Result<u64, ExecutorCostsError> {
    planes(layout)?
        .iter()
        .try_fold(0u64, |largest, (element, width)| {
            element
                .canonical_byte_len(&[depth + 1, KV_HEADS, *width])
                .map(|bytes| largest.max(bytes))
                .map_err(|cause| failed("history planes")(&cause))
        })
}

/// The slab store of one sequence's `layout` history at `depth` tokens, as
/// the engine's geometry rule lays out a store of its `depth` + 1 rows in
/// the granules of a state pool of it alone (`planning::state_pool_granule`): its
/// rows per slab, regions, slab layout and slabs. A slab holds no more
/// pages than the rows take: the rule's slabs fill a granule that a
/// shallow history reads a small part of, and every argument set of a
/// rotation holds a store of its own, so a rotation of many shallow sets
/// would allocate many times the bytes it spans (625 sets of 64 MiB, 41 GB,
/// for the 1.7 MB a 4-vCPU EPYC's dense history reads at depth 420).
fn history_store(
    layout: KvCodec,
    depth: u64,
) -> Result<(u64, Vec<SlabRegion>, SlabLayout, u64), ExecutorCostsError> {
    let rows = depth + 1;
    let regions = planes(layout)?
        .into_iter()
        .map(|(element, width)| SlabRegion {
            element,
            row_shape: vec![KV_HEADS, width],
        })
        .collect::<Vec<_>>();
    let pages = magnitude_state::history_pages(
        usize::try_from(rows).map_err(|_| ExecutorCostsError::new("depth exceeds usize"))?,
        0,
    );
    let page_rows = pages.page_rows as u64;
    let page = SlabLayout::for_regions(page_rows, page_rows, &regions).map_err(|cause| failed("history slabs")(&cause))?;
    let granule = crate::planning::state_pool_granule(Some(crate::planning::PoolSlab::of(&page))).map_err(ExecutorCostsError::new)?;
    let geometry = pages.in_granule(token_bytes(layout)?, granule).map_err(ExecutorCostsError::new)?;
    let rows_per_slab = (geometry.slab_rows as u64).min(rows.next_multiple_of(page_rows));
    let slab = SlabLayout::for_regions(rows_per_slab, rows, &regions)
        .map_err(|cause| failed("history slabs")(&cause))?;
    Ok((rows_per_slab, regions, slab, rows.div_ceil(rows_per_slab)))
}

/// A history's run of storage: each region's plane of the `slabs` slabs'
/// rows, one after another, each starting at a multiple of the slab
/// alignment. The offset of each plane, and the run's bytes.
fn history_planes(
    regions: &[SlabRegion],
    rows_per_slab: u64,
    slabs: u64,
    slab: &SlabLayout,
) -> Result<(Vec<u64>, u64), ExecutorCostsError> {
    let mut end = 0;
    let mut offsets = Vec::with_capacity(regions.len());
    for region in regions {
        offsets.push(end);
        let extents = std::iter::once(slabs * rows_per_slab).chain(region.row_shape.iter().copied()).collect::<Vec<_>>();
        let (bytes, _) = Tensor::canonical_layout(region.element, &extents).map_err(|cause| failed("history planes")(&cause))?;
        end += bytes.next_multiple_of(slab.slab_alignment);
    }
    Ok((offsets, end))
}

impl AttendCase {
    /// The rotated operand of `sets` argument sets: each set's history, one
    /// run of its store's slabs.
    fn operand(layout: KvCodec, depth: u64, sets: u64) -> Result<Operand, ExecutorCostsError> {
        let (rows_per_slab, regions, slab, slabs) = history_store(layout, depth)?;
        let (_, bytes) = history_planes(&regions, rows_per_slab, slabs, &slab)?;
        Ok(Operand {
            element: Element::bool(),
            extents: vec![bytes],
            count: sets,
            alignment: slab.slab_alignment,
        })
    }

    /// `sets` argument sets, each with history planes of its own along
    /// `route`; the row's operands and tables are one set's for all.
    fn new(
        charges: &seismic::Charges,
        backings: &mut Backings,
        layout: KvCodec,
        route: &Route,
        depth: u64,
        sets: u64,
    ) -> Result<Vec<Self>, ExecutorCostsError> {
        let [histories] = backings.lay_out(charges, route, [Self::operand(layout, depth, sets)?])?;
        Self::over(charges, backings, layout, depth, histories)
    }

    /// One argument set per history of `histories`, each [`Self::operand`]'s
    /// run of slabs of `backings`, which restore the row each set appends.
    fn over(
        charges: &seismic::Charges,
        backings: &mut Backings,
        layout: KvCodec,
        depth: u64,
        histories: Vec<Tensor>,
    ) -> Result<Vec<Self>, ExecutorCostsError> {
        let error = failed("attention arguments");
        let zeros = |element, extents: &[u64]| {
            Tensor::zeros(charges, element, extents).map_err(|cause| error(&cause))
        };
        let host = |element, extents: &[u64], bytes: Vec<u8>| {
            Tensor::from_host(charges, element, extents, &bytes).map_err(|cause| error(&cause))
        };
        let words = |values: &[i32]| {
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect()
        };
        let floats = |values: &[f32]| {
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect()
        };
        let position =
            i32::try_from(depth).map_err(|_| ExecutorCostsError::new("depth exceeds i32"))?;
        // One row of one sequence appending at `depth` and seeing every
        // token before it, as the batch builder lays it out.
        let slot = Slot {
            rows: vec![Row {
                token: 0,
                coordinates: [position, position, position, 0],
                histories: vec![RowHistory {
                    visible: vec![[0, position]],
                    fresh_start: 0,
                    bidirectional_end: None,
                    destination: position,
                }],
                demand: Demand::NONE,
                select: None,
            }],
            bank: 1,
            previous_tape: 0,
            following_bank: 2,
            stop: 1,
            front: 0,
        };
        let tables = PackedRowTables::pack(
            &[slot],
            1,
            ClassLimits {
                rows: 1,
                segments: 1,
                slots: 1,
            },
        )
        .map_err(|cause| error(&cause))?;
        let history = &tables.histories[0];
        let rotary = rotary();
        let components = crate::operators::attention::graph::rotary_components(&rotary)
            .map_err(|cause| error(&cause))?;
        let rows = depth + 1;
        let heads = KV_HEADS * GROUP;
        let query = zeros(Element::bf16(), &[1, heads, HEAD_WIDTH])?;
        let gate = zeros(Element::bf16(), &[1, heads, 0])?;
        let key = zeros(Element::bf16(), &[1, 1, KV_HEADS * HEAD_WIDTH])?;
        let value = zeros(Element::bf16(), &[1, 1, KV_HEADS * HEAD_WIDTH])?;
        let norms = zeros(Element::f32(), &[0, HEAD_WIDTH])?;
        let sinks = zeros(Element::f32(), &[0, heads])?;
        let form = zeros(Element::i32(), &[0, 0, 0, 0, 0])?;
        let dense_form = zeros(Element::i32(), &[0, 0, 0, 0, 0, 0, 0])?;
        let selected_rows = zeros(Element::i32(), &[1, 0])?;
        let selected = zeros(Element::bf16(), &[0, KV_HEADS, HEAD_WIDTH])?;
        let rotary_components = host(Element::i32(), &[ROTARY_PAIRS], words(&components))?;
        let rotary_frequencies = host(
            Element::f32(),
            &[ROTARY_PAIRS],
            floats(&crate::operators::attention::graph::rotary_frequencies(
                &rotary,
            )),
        )?;
        let rotary_amplitudes = host(
            Element::f32(),
            &[ROTARY_PAIRS],
            floats(&crate::operators::attention::graph::rotary_amplitudes(
                &rotary,
            )),
        )?;
        let coordinates = host(Element::i32(), &[1, 4], words(&tables.coordinates.concat()))?;
        let visible = host(
            Element::i32(),
            &[1, 1, 2],
            words(&history.visible.concat().concat()),
        )?;
        let fresh = host(Element::i32(), &[1, 2], words(&history.fresh.concat()))?;
        let destinations = host(Element::i32(), &[1], words(&history.destinations))?;
        // Each set's history in a store of its own over its run of slabs.
        let (rows_per_slab, regions, slab, slabs) = history_store(layout, depth)?;
        let (offsets, _) = history_planes(&regions, rows_per_slab, slabs, &slab)?;
        let pool = crate::experts::fixture_pool(charges, seismic::Contract::DeviceOnly, rows_per_slab, rows, &regions, slabs)
            .map_err(|cause| error(&cause))?;
        let slab_rows = u32::try_from(rows_per_slab)
            .map_err(|_| ExecutorCostsError::new("history slab rows exceed u32"))?;
        histories
            .into_iter()
            .map(|run| {
                let lent = regions
                    .iter()
                    .zip(&offsets)
                    .map(|(region, &offset)| {
                        let extents = std::iter::once(slabs * rows_per_slab).chain(region.row_shape.iter().copied()).collect::<Vec<_>>();
                        run.region(region.element, &extents, offset)
                    })
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|cause| error(&cause))?;
                let store = SlabTensor::in_pool_over(charges, &pool, rows_per_slab, rows, &regions, lent)
                    .map_err(|cause| error(&cause))?;
                // The row the call appends, at `depth`, in every plane.
                backings.writes(
                    (0..regions.len())
                        .map(|region| store.region_rows(region, depth, 1))
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(|cause| error(&cause))?,
                );
                let planes = (0..regions.len())
                    .map(|region| store.logical_region(region).map_err(|cause| error(&cause)))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(Self {
                    query: query.clone(),
                    gate: gate.clone(),
                    key: key.clone(),
                    value: value.clone(),
                    norms: norms.clone(),
                    sinks: sinks.clone(),
                    form: form.clone(),
                    dense_form: dense_form.clone(),
                    selected_rows: selected_rows.clone(),
                    selected: selected.clone(),
                    rotary_components: rotary_components.clone(),
                    rotary_frequencies: rotary_frequencies.clone(),
                    rotary_amplitudes: rotary_amplitudes.clone(),
                    coordinates: coordinates.clone(),
                    visible: visible.clone(),
                    fresh: fresh.clone(),
                    destinations: destinations.clone(),
                    _history: store,
                    planes,
                    slab_rows,
                })
            })
            .collect()
    }

    fn dense(&mut self) -> attention_decode::Args<'_> {
        let [key, value] = &mut self.planes[..] else {
            unreachable!("dense history has two planes");
        };
        attention_decode::Args {
            query: &self.query,
            gate: &self.gate,
            key: &self.key,
            value: &self.value,
            query_norm: &self.norms,
            key_norm: &self.norms,
            value_norm: &self.norms,
            sinks: &self.sinks,
            rotary_components: &self.rotary_components,
            rotary_frequencies: &self.rotary_frequencies,
            rotary_amplitudes: &self.rotary_amplitudes,
            coordinates: &self.coordinates,
            visible: &self.visible,
            fresh: &self.fresh,
            destinations: &self.destinations,
            selected_rows: &self.selected_rows,
            selected: &self.selected,
            history_key: key,
            history_value: value,
            form: &self.dense_form,
            epsilon: 1e-6,
            scale: 1.0 / (HEAD_WIDTH as f32).sqrt(),
            gate_function: 0,
            slab_rows: self.slab_rows,
            selected_slab_rows: 1,
            key_block: 0,
            key_element: 0,
            key_scale: 0,
            key_amax_floor: 0.0,
        }
    }

    fn affine(&mut self) -> attention_decode_k8v4::Args<'_> {
        let [key_codes, key_coefficients, value_codes, value_coefficients] = &mut self.planes[..]
        else {
            unreachable!("affine history has four planes");
        };
        attention_decode_k8v4::Args {
            query: &self.query,
            gate: &self.gate,
            key: &self.key,
            value: &self.value,
            query_norm: &self.norms,
            key_norm: &self.norms,
            value_norm: &self.norms,
            sinks: &self.sinks,
            rotary_components: &self.rotary_components,
            rotary_frequencies: &self.rotary_frequencies,
            rotary_amplitudes: &self.rotary_amplitudes,
            coordinates: &self.coordinates,
            visible: &self.visible,
            fresh: &self.fresh,
            destinations: &self.destinations,
            history_key_codes: key_codes,
            history_key_coefficients: key_coefficients,
            history_value_codes: value_codes,
            history_value_coefficients: value_coefficients,
            form: &self.form,
            epsilon: 1e-6,
            scale: 1.0 / (HEAD_WIDTH as f32).sqrt(),
            gate_function: 0,
            slab_rows: self.slab_rows,
        }
    }
}

/// The statics of the reference attention: one row that appends its own
/// key and value, no gate, head norms or sinks, and `layout`'s planes.
fn attention_values(layout: KvCodec) -> Result<Vec<(&'static str, u64)>, ExecutorCostsError> {
    let mut values = vec![
        ("KV", KV_HEADS),
        ("G", GROUP),
        ("P", ROTARY_PAIRS),
        ("S", STATIC_WIDTH),
        ("I", 0),
        ("U", 0),
        ("F", 1),
        ("NQ", 0),
        ("N", 0),
        ("NV", 0),
        ("SK", 0),
        ("RA", 0),
        ("RT", 0),
        ("RO", 0),
        ("VK", 0),
        ("AB", 0),
    ];
    // An affine layout's statics are its planes' widths; the dense entry's
    // also its key rounding and picks (none).
    match planes(layout)?[..] {
        [key_codes, key_coefficients, value_codes, value_coefficients] => values.extend([
            ("KC", key_codes.1),
            ("KP", key_coefficients.1),
            ("VC", value_codes.1),
            ("VP", value_coefficients.1),
        ]),
        _ => values.extend([("KR", 0), ("KS", 0)]),
    }
    Ok(values)
}

/// A decode attention entry and the arguments of its calls.
trait Attention: Entry + Sized {
    fn entry() -> BoundEntry<Self>;
    fn args(case: &mut AttendCase) -> Self::Args<'_>;
    /// Its program in the walk's set.
    fn program(programs: &ProgramSet) -> &Program<Self>;
    /// Its kernel as formed.
    fn formed(programs: &Programs) -> &Forming<Self>;
}

impl Attention for attention_decode::Entry {
    fn entry() -> BoundEntry<Self> {
        attention_decode::native_entry_with(attention_decode::Elements { A: Element::bf16() })
    }
    fn args(case: &mut AttendCase) -> Self::Args<'_> {
        case.dense()
    }
    fn program(programs: &ProgramSet) -> &Program<Self> {
        &programs.walk().dense
    }
    fn formed(programs: &Programs) -> &Forming<Self> {
        &programs.walk().dense
    }
}

impl Attention for attention_decode_k8v4::Entry {
    fn entry() -> BoundEntry<Self> {
        attention_decode_k8v4::native_entry_with(attention_decode_k8v4::Elements {
            A: Element::bf16(),
        })
    }
    fn args(case: &mut AttendCase) -> Self::Args<'_> {
        case.affine()
    }
    fn program(programs: &ProgramSet) -> &Program<Self> {
        &programs.walk().affine
    }
    fn formed(programs: &Programs) -> &Forming<Self> {
        &programs.walk().affine
    }
}

/// A sealed graph with every port bound to a tensor of its own, run as a
/// decode runs its steps.
struct SealedGraph {
    plan: seismic::NativeGraphPlan,
    bound: Vec<(seismic::NativePort, Tensor)>,
}

/// What of a graph's runs a point's key names it times: the device time
/// of a run (0), or its host time, each run waited for (1) or queued behind
/// the last (2).
fn timing_ordinal(timing: GraphTiming) -> u64 {
    match timing {
        GraphTiming::Device => 0,
        GraphTiming::Waited => 1,
        GraphTiming::Queued => 2,
    }
}

impl SealedGraph {
    /// The graph's runs over its bound tensors, timed as `timing` says.
    fn point(&self, charges: &seismic::Charges, timing: GraphTiming) -> Result<Point, ExecutorCostsError> {
        let error = failed("graph point");
        let mut bindings = self.plan.bindings();
        for (port, tensor) in &self.bound {
            bindings.set(charges, port, tensor).map_err(|cause| error(&cause))?;
        }
        self.plan
            .point(charges, bindings, timing)
            .map(Point::Graph)
            .map_err(|cause| error(&cause))
    }
}

/// The launch graph: [`GRAPH_CALLS`] dependent `conditioning_overlay` calls
/// of one row, each reading the last one's output.
fn launch_graph(
    charges: &seismic::Charges,
    kernel: &NativeKernel<conditioning_overlay::Entry>,
) -> Result<SealedGraph, ExecutorCostsError> {
    let error = failed("launch graph");
    let mut graph = charges.device().native_graph();
    let mut port = || {
        graph
            .port(Element::f32(), &[1, GRAPH_WIDTH])
            .map_err(|cause| error(&cause))
    };
    let mut ports = [port()?, port()?];
    for call in 0..GRAPH_CALLS {
        let [first, second] = &mut ports;
        let (input, out) = if call % 2 == 0 {
            (&*first, second)
        } else {
            (&*second, first)
        };
        graph
            .enqueue(
                kernel,
                conditioning_overlay::WorkflowArgs {
                    input: input.tensor().into(),
                    out: out.tensor_mut().into(),
                },
            )
            .map_err(|cause| error(&cause))?;
    }
    let plan = graph.seal().map_err(|cause| error(&cause))?;
    let bound = ports
        .into_iter()
        .map(|port| {
            Tensor::zeros(charges, Element::f32(), &[1, GRAPH_WIDTH])
                .map(|tensor| (port, tensor))
                .map_err(|cause| error(&cause))
        })
        .collect::<Result<_, _>>()?;
    Ok(SealedGraph { plan, bound })
}

/// `dense_output` onto the residual from the chain's query-wide product.
fn output(weight: Element, features: u64) -> Formation<dense_output::Entry> {
    Formation::new(
        dense_output::native_entry_with(dense_output::Elements {
            A: Element::bf16(),
            DW: weight,
        }),
        &[
            ("H", HIDDEN),
            ("SN", 1),
            ("IN", 0),
            ("F", features),
            ("DS", 0),
            ("DB", bound_extent(weight)),
        ],
    )
}

fn copy() -> Formation<conditioning_overlay::Entry> {
    Formation::new(conditioning_overlay::native_entry(), &[])
}

fn attend<E: Attention>(layout: KvCodec) -> Result<Formation<E>, ExecutorCostsError> {
    Ok(Formation::new(E::entry(), &attention_values(layout)?))
}

/// The formed kernels of the composition chain's layer.
struct ChainKernels<'p> {
    expand: &'p NativeKernel<dense_expand::Entry>,
    attend: &'p NativeKernel<attention_decode::Entry>,
    output: &'p NativeKernel<dense_output::Entry>,
    copy: &'p NativeKernel<conditioning_overlay::Entry>,
}

impl<'p> ChainKernels<'p> {
    /// The chain's kernels of `programs`, its projection at decode rows over
    /// `weight`.
    fn of(programs: &'p Programs, weight: Element) -> Result<Self, Unformed<ExecutorCostsError>> {
        Ok(Self {
            expand: programs.expand(weight, Rows::Decode)?,
            attend: programs.kernel(&programs.walk().dense)?,
            output: programs.kernel(&programs.walk().output)?,
            copy: programs.kernel(&programs.walk().copy)?,
        })
    }
}

/// The operands of the composition chain: `sets` layers' projection
/// weights, down weights and dense history in one layout, each set's own, so
/// a chain cycling through them reads them from memory as a model's layers
/// do; the row's operands, one set's for all; the down projection's bound,
/// and the residual each layer's copy writes.
struct ChainOperands {
    expand: Vec<ExpandCase>,
    attend: Vec<AttendCase>,
    downs: Vec<Tensor>,
    down_bound: Tensor,
    residual: Tensor,
    features: u64,
}

impl ChainOperands {
    /// The operands of `sets` layers over `weight` weights at F `features`
    /// and `depth` tokens of dense history, its weights and history along
    /// `route`.
    fn new(
        charges: &seismic::Charges,
        backings: &mut Backings,
        weight: Element,
        features: u64,
        route: &Route,
        depth: u64,
        sets: u64,
    ) -> Result<Self, ExecutorCostsError> {
        let [gate_weights, up_weights] = ExpandCase::operands(weight, features, sets)?;
        let [gates, ups, downs, histories] = backings.lay_out(
            charges,
            route,
            [
                gate_weights,
                up_weights,
                Operand::canonical(weight, &[HIDDEN, features], sets)?,
                AttendCase::operand(KvCodec::Dense, depth, sets)?,
            ],
        )?;
        let zeros = |element, extents: &[u64]| {
            Tensor::zeros(charges, element, extents)
                .map_err(|cause| failed("composition chain arguments")(&cause))
        };
        Ok(Self {
            expand: ExpandCase::over(charges, weight, 1, gates, ups)?,
            attend: AttendCase::over(charges, backings, KvCodec::Dense, depth, histories)?,
            downs,
            down_bound: zeros(Element::f32(), &[bound_extent(weight)])?,
            residual: zeros(Element::f32(), &[1, HIDDEN])?,
            features,
        })
    }
}

/// The composition chain: `layers` layers of [`CHAIN_LAYER_CALLS`] calls of
/// the engine's decode kernels at one row, from the walk's formed kernels:
/// each layer's gate/up projection (`dense_expand`, F `features`), whose
/// product's first query-wide values are the dense attention's query at
/// `depth` tokens and whose whole product the down projection
/// (`dense_output`) takes onto the residual, which a row op's copy
/// (`conditioning_overlay`) hands to the next layer. The `i`th layer binds
/// the weights and history of the operands' set `i` modulo their sets.
fn composition_chain(
    device: &Device,
    kernels: ChainKernels<'_>,
    operands: &ChainOperands,
    layers: usize,
) -> Result<SealedGraph, ExecutorCostsError> {
    let error = failed("composition chain");
    let ChainKernels {
        expand: expand_kernel,
        attend: attend_kernel,
        output: output_kernel,
        copy: copy_kernel,
    } = kernels;
    let ChainOperands {
        expand: expands,
        attend: attends,
        downs,
        down_bound,
        residual: residual_tensor,
        features,
    } = operands;
    let features = *features;
    // The row's operands, one set's for all.
    let (expand, attend) = (&expands[0], &attends[0]);
    let mut graph = device.native_graph();
    let mut bound = Vec::new();
    let mut bind = |graph: &mut seismic::NativeGraph, tensor: &Tensor| {
        let port = graph
            .port(tensor.element(), tensor.extents())
            .map_err(|cause| error(&cause))?;
        bound.push((port.clone(), tensor.clone()));
        Ok::<_, ExecutorCostsError>(port)
    };
    let mut residual = bind(&mut graph, residual_tensor)?;
    let norm = bind(&mut graph, &expand.norm)?;
    let rows = bind(&mut graph, &expand.out_rows)?;
    let scale = bind(&mut graph, &expand.scale)?;
    let expand_bound = bind(&mut graph, &expand.bound)?;
    let down_bound = bind(&mut graph, down_bound)?;
    let attention_gate = bind(&mut graph, &attend.gate)?;
    let key = bind(&mut graph, &attend.key)?;
    let value = bind(&mut graph, &attend.value)?;
    let norms = bind(&mut graph, &attend.norms)?;
    let sinks = bind(&mut graph, &attend.sinks)?;
    let form = bind(&mut graph, &attend.dense_form)?;
    let selected_rows = bind(&mut graph, &attend.selected_rows)?;
    let selected = bind(&mut graph, &attend.selected)?;
    let components = bind(&mut graph, &attend.rotary_components)?;
    let frequencies = bind(&mut graph, &attend.rotary_frequencies)?;
    let amplitudes = bind(&mut graph, &attend.rotary_amplitudes)?;
    let coordinates = bind(&mut graph, &attend.coordinates)?;
    let visible = bind(&mut graph, &attend.visible)?;
    let fresh = bind(&mut graph, &attend.fresh)?;
    let destinations = bind(&mut graph, &attend.destinations)?;
    // Each set's weights and history.
    let mut sets = expands
        .iter()
        .zip(attends)
        .zip(downs)
        .map(|((expand, attend), down)| {
            Ok::<_, ExecutorCostsError>((
                bind(&mut graph, &expand.gate)?,
                bind(&mut graph, &expand.up)?,
                bind(&mut graph, down)?,
                bind(&mut graph, &attend.planes[0])?,
                bind(&mut graph, &attend.planes[1])?,
            ))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let count = sets.len();
    for layer in 0..layers {
        let (gate, up, down, history_key, history_value) = &mut sets[layer % count];
        let product = graph
            .enqueue(
                expand_kernel,
                dense_expand::WorkflowArgs {
                    residual: residual.tensor().into(),
                    norm: norm.tensor().into(),
                    gate_weight: gate.tensor().into(),
                    up_weight: up.tensor().into(),
                    out_rows: rows.tensor().into(),
                    eps: (1e-6).into(),
                    activation: 0.into(),
                    gate_scale: scale.tensor().into(),
                    up_scale: scale.tensor().into(),
                    gate_bound: expand_bound.tensor().into(),
                    up_bound: expand_bound.tensor().into(),
                    glu_limit: (&crate::operators::glu_limit(rows.tensor(), None)).into(),
                    rht: (&crate::operators::rht_mode(rows.tensor(), 0)).into(),
                },
            )
            .map_err(|cause| error(&cause))?
            .value;
        // The attention's query is the product's first query-wide values.
        let query = product
            .reshape(&[features / QUERY_WIDTH, QUERY_WIDTH])
            .slice_leading(0, 1)
            .reshape(&[1, KV_HEADS * GROUP, HEAD_WIDTH]);
        graph
            .enqueue(
                attend_kernel,
                attention_decode::WorkflowArgs {
                    query: (&query).into(),
                    gate: attention_gate.tensor().into(),
                    key: key.tensor().into(),
                    value: value.tensor().into(),
                    query_norm: norms.tensor().into(),
                    key_norm: norms.tensor().into(),
                    value_norm: norms.tensor().into(),
                    sinks: sinks.tensor().into(),
                    rotary_components: components.tensor().into(),
                    rotary_frequencies: frequencies.tensor().into(),
                    rotary_amplitudes: amplitudes.tensor().into(),
                    coordinates: coordinates.tensor().into(),
                    visible: visible.tensor().into(),
                    fresh: fresh.tensor().into(),
                    destinations: destinations.tensor().into(),
                    selected_rows: selected_rows.tensor().into(),
                    selected: selected.tensor().into(),
                    history_key: history_key.tensor_mut().into(),
                    history_value: history_value.tensor_mut().into(),
                    form: form.tensor().into(),
                    epsilon: (1e-6).into(),
                    scale: (1.0 / (HEAD_WIDTH as f32).sqrt()).into(),
                    gate_function: 0.into(),
                    slab_rows: attend.slab_rows.into(),
                    selected_slab_rows: 1.into(),
                    key_block: 0.into(),
                    key_element: 0.into(),
                    key_scale: 0.into(),
                    key_amax_floor: 0.0.into(),
                },
            )
            .map_err(|cause| error(&cause))?;
        let inject = residual.tensor().slice_leading(0, 0).reshape(&[residual_tensor.extents()[0], 0]);
        let summed = graph
            .enqueue(
                output_kernel,
                dense_output::WorkflowArgs {
                    residual: residual.tensor().into(),
                    inject: (&inject).into(),
                    product: (&product).into(),
                    down_weight: down.tensor().into(),
                    out_rows: rows.tensor().into(),
                    down_scale: scale.tensor().into(),
                    down_bound: down_bound.tensor().into(),
                },
            )
            .map_err(|cause| error(&cause))?
            .value;
        graph
            .enqueue(
                copy_kernel,
                conditioning_overlay::WorkflowArgs {
                    input: (&summed).into(),
                    out: residual.tensor_mut().into(),
                },
            )
            .map_err(|cause| error(&cause))?;
    }
    let plan = graph.seal().map_err(|cause| error(&cause))?;
    Ok(SealedGraph { plan, bound })
}

/// One formed kernel's calls cycling through the argument sets `cases`
/// makes, its rotated operands views of the job's backings; `kernel` picks
/// it from the walk's programs.
fn calls<'f, E: Entry, C: 'f>(
    kernel: impl for<'p> Fn(&'p Programs) -> Result<&'p NativeKernel<E>, Unformed<ExecutorCostsError>>
        + 'f,
    cases: impl Fn(&seismic::Charges, &mut Backings) -> Result<Vec<C>, ExecutorCostsError> + 'f,
    args: for<'a> fn(&'a mut C) -> E::Args<'a>,
) -> impl FnMut(&seismic::Charges, &Programs, &mut Backings) -> Result<Point, Unformed<ExecutorCostsError>> + 'f
{
    move |charges, programs, backings| {
        let kernel = kernel(programs)?;
        let mut cases = cases(charges, backings).map_err(Unformed::Now)?;
        kernel
            .point(charges, cases.iter_mut().map(args).collect())
            .map(Point::Kernel)
            .map_err(|error| Unformed::Now(failed(E::NAME)(&error)))
    }
}

/// One timing of the launch graph. A host timing is made with no program
/// forming beside it ([`Programs::quiet`]).
fn launch_graph_point<T: Times>(
    times: &mut T,
    programs: &ProgramSet,
    copy: &KernelIdentity,
    timing: GraphTiming,
    share: Share,
) -> Result<Timing, Stop<T::Missing>> {
    let point = PointSpec::new(
        vec![copy.clone()],
        &[("calls", GRAPH_CALLS as u64), ("width", GRAPH_WIDTH)],
        &[("timing", timing_ordinal(timing))],
    );
    let mut build = |charges: &seismic::Charges, formed: &Programs, _: &mut Backings| {
        let copy = formed.kernel(&formed.walk().copy)?;
        launch_graph(charges, copy)
            .and_then(|graph| graph.point(charges, timing))
            .map_err(Unformed::Now)
    };
    let share = match timing {
        GraphTiming::Device => share,
        GraphTiming::Waited | GraphTiming::Queued => share.on_host(),
    };
    times.time(point, programs, &mut build, share)
}

/// What the walk reads, one step at a time, in its order ([`plan`]).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Step {
    /// A point of a format's weight rate along the route at an index of the
    /// walk's routes ([`Routes::iter`]).
    WeightRate(usize, Element, Pass),
    /// One timing of the launch graph.
    Launch(GraphTiming),
    /// One point of a history layout's ladder.
    Rung(KvCodec, Rung),
    /// The composition chain.
    Chain,
    /// A format's matrix throughput.
    Matrix(Element),
    /// The decode form's row line (4-row and 8-row GEMV slope and intercept).
    DecodeLine,
}

/// A point of a weight rate: its pilot, its calls over one argument set,
/// which decides whether they rotate ([`UNROTATED`]); or its rate, read
/// over the sets that span the cache, or the pilot's one where memory
/// cannot move its calls. The activation dtype's calls stream from memory
/// by what its rate is, and have no pilot: its rate prices the bytes every
/// other pilot weighs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pass {
    Pilot,
    Rate,
}

/// A point of a history ladder: its pilot, one argument set at the first
/// depth, which decides whether its rungs rotate ([`UNROTATED`]); or the
/// rung at an index of [`HISTORY_DEPTHS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rung {
    Pilot,
    Depth(usize),
}

/// The rungs of a ladder the plan reads early: its two shallowest, the
/// fewest a line with a fixed cost runs through.
const FIRST_RUNGS: usize = 2;

impl Step {
    /// The probe: the activation dtype's rate along device storage's first
    /// route, the walk's first step. The costs need it, and price every
    /// figure not read from it ([`ExecutorCosts`]); and the first point
    /// measured establishes the device's sustained clock with its own work.
    fn probe() -> Self {
        Self::WeightRate(0, Element::bf16(), Pass::Rate)
    }

    /// Whether it reads a figure the costs require ([`Required`]).
    fn required(self) -> bool {
        matches!(self, Self::Launch(_) | Self::Chain)
    }

    /// Whether it reads a format's rate streaming from memory, which its
    /// pilot prices until then.
    fn streams(self) -> bool {
        matches!(self, Self::WeightRate(_, format, Pass::Rate) if format != Element::bf16())
    }

    /// How many timed points this step visits.
    fn points(self) -> usize {
        match self {
            Self::DecodeLine => DECODE_LINE_ROWS.len(),
            _ => 1,
        }
    }

    /// The figure this step reads, which the costs price from the others
    /// where it ended ([`Cannot`]); none for the figures the costs require
    /// ([`Required`]), whose ending is the walk's own.
    fn unobtainable(self, walk: &Walk<'_>, cannot: Cannot, error: &ExecutorCostsError) -> Option<Unobtainable> {
        let figure = match self {
            Self::WeightRate(0, format, Pass::Rate) if format == Element::bf16() => return None,
            Self::WeightRate(route, format, _) if format == Element::bf16() => Derived::ActivationRate(walk.routes[route].route),
            Self::WeightRate(route, format, _) => Derived::WeightRate(walk.routes[route].route, format),
            Self::Matrix(format) if format == Element::bf16() => Derived::ActivationMatrix,
            Self::Matrix(format) => Derived::MatrixThroughput(format),
            Self::DecodeLine => Derived::DecodeLine,
            Self::Rung(layout, _) => Derived::History(layout),
            Self::Launch(_) | Self::Chain => return None,
        };
        Some(Unobtainable { figure, step: self.to_string(), cannot, reason: error.to_string() })
    }
}

impl fmt::Display for Step {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WeightRate(_, format, pass) => {
                write!(formatter, "the {} weight rate's {pass:?}", format.name())
            }
            Self::Launch(timing) => write!(formatter, "the launch graph's {timing:?} time"),
            Self::Rung(layout, rung) => {
                write!(formatter, "the {} attention's {rung:?}", layout.identity())
            }
            Self::Chain => formatter.write_str("the composition chain"),
            Self::Matrix(format) => write!(formatter, "the {} matrix throughput", format.name()),
            Self::DecodeLine => formatter.write_str("the decode line"),
        }
    }
}

/// Every step of the walk over `routes` and `formats` after its probe
/// ([`Step::probe`]), in its order, each figure before those priced closer
/// without it: first the activation dtype along device storage's other
/// routes. The launch graph's runs follow it, as the graph's trivial calls
/// leave a GPU at a clock it does not sustain under a step's load (an RTX
/// 3090's Vulkan launch read 13.6 µs so, 3.1 µs after streaming work); then
/// the dense history's first rungs, which the composition chain reads (a
/// CPU's attention reads its history at a hundredth of memory's rate, which
/// prices history unread: 110 to 310 MB/s against 30 GB/s on a 4-vCPU EPYC
/// 7763); the activation dtype's matrix throughput, during which the affine
/// attention's compile (the job's longest) ends; and what touches the host,
/// once no compile shares it: the launch graph's host times, then host
/// storage's routes, which hold only rows, last of what touches the host so
/// their backings are released beside the device points after them
/// ([`Releaser`]); then every other format's pilot along each device
/// storage route, without which it is priced at the activation dtype's
/// figures (a 12-core M6's CPU formats stream at 0.05 to 0.58 of bf16 and
/// multiply at 0.13 to 0.83 of it, 2026-10-22). Then the
/// rest, the figures priced furthest off until read first: the formats'
/// streaming rates, which a pilot may price up to twice as fast and which
/// the walk reads in the order their pilots price them furthest off
/// ([`Read::overlap`]); then each layout's deeper rungs (a GB10's CPU priced
/// 75K tokens 33% slow on its first rungs' line, 2026-10-22); then the
/// formats' matrix throughputs, which their pilots price within the 7 to
/// 9.4 eighths of a row's time eight rows took on a 12-core M6's CPU, and
/// which price a step only where arithmetic bounds it.
/// Background-refinement measurement priority for non-activation weight
/// formats: catalog and commonly served quantized formats (`Q4_K`, `Elastic1..4`,
/// `Q8_0`, `NVFP4`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XXS`, `Q3_K`) run first
/// in `CostWalk::Whole` rather than being starved behind rare legacy GGUF types.
fn format_priority(format: Element) -> usize {
    match format.representation() {
        "q4k" => 0,
        "el4p3" => 1,
        "el4p4" => 2,
        "el4p2" => 3,
        "el4p1" => 4,
        "q8g32s" => 5,
        "nvfp4g16" | "nvfp4g16a4" | "nvfp4g16a4f" => 6,
        "iq3s" => 7,
        "iq3xxs" => 8,
        "iq2s" => 9,
        "iq2xxs" => 10,
        "q3k" => 11,
        _ if format.is_trellis() => 12,
        _ => 13,
    }
}

fn plan(routes: &[&Route], formats: &[Element]) -> Vec<Step> {
    let activation = Element::bf16();
    let mut others = formats
        .iter()
        .copied()
        .filter(|format| *format != activation)
        .collect::<Vec<_>>();
    others.sort_by_key(|&format| format_priority(format));
    // Measure `CHAIN_FORMAT` (`Q4_K`) on device route 0 during `CostWalk::Required`
    // (its decode kernel is already formed for `Step::Chain`) so composition
    // ratios and unmeasured quantized formats never fall back to raw `BF16`.
    let chain_early = others.iter().copied().find(|format| format.representation() == "q4k");
    let (device, host): (Vec<usize>, Vec<usize>) =
        (0..routes.len()).partition(|&index| routes[index].storage == Storage::Device);
    let first_rungs = |layout| {
        [Rung::Pilot, Rung::Depth(0), Rung::Depth(1)].map(move |rung| Step::Rung(layout, rung))
    };
    let mut steps = Vec::new();
    steps.extend(
        device
            .iter()
            .map(|&route| Step::WeightRate(route, activation, Pass::Rate))
            .filter(|step| *step != Step::probe()),
    );
    steps.push(Step::Launch(GraphTiming::Device));
    steps.extend(first_rungs(KvCodec::Dense));
    if let Some(chain) = chain_early {
        steps.push(Step::WeightRate(0, chain, Pass::Pilot));
        steps.push(Step::WeightRate(0, chain, Pass::Rate));
    }
    steps.push(Step::Chain);
    steps.push(Step::Matrix(activation));
    if let Some(chain) = chain_early {
        steps.push(Step::Matrix(chain));
    }
    steps.push(Step::DecodeLine);
    steps.extend(first_rungs(KvCodec::AffineK8V4));
    steps.extend([GraphTiming::Waited, GraphTiming::Queued].map(Step::Launch));
    steps.extend(
        host.iter()
            .map(|&route| Step::WeightRate(route, activation, Pass::Rate)),
    );
    for pass in [Pass::Pilot, Pass::Rate] {
        for &route in &device {
            steps.extend(
                others
                    .iter()
                    .copied()
                    .filter(|&format| !(route == 0 && chain_early == Some(format)))
                    .map(|format| Step::WeightRate(route, format, pass)),
            );
        }
    }
    steps.extend(
        others
            .iter()
            .copied()
            .filter(|&format| chain_early != Some(format))
            .map(Step::Matrix),
    );
    steps.extend(HISTORY_LAYOUTS.into_iter().flat_map(|layout| {
        (FIRST_RUNGS..HISTORY_DEPTHS.len()).map(move |index| Step::Rung(layout, Rung::Depth(index)))
    }));
    steps
}

/// What a walk gives: the costs, whether a point it reached no record holds
/// (whose figure is priced until a job measures it), and why each step
/// whose figure is otherwise priced could not be read outside its points'
/// timings (a kernel's identity that cannot be derived), which the job
/// reports.
struct Walked<M> {
    /// The costs, or the required figures unread.
    costs: Result<ExecutorCosts, Vec<Required>>,
    pending: bool,
    /// The first point of a required figure no record holds.
    missing: Option<M>,
    failures: Vec<ExecutorCostsError>,
}

/// The walk: every step of its [`plan`], in order, and the costs derived
/// from their timings. Where the probe, its first, has none, the walk ends
/// without costs. Any other step that has none leaves its figure priced
/// from those read ([`ExecutorCosts`]), and a ladder's step that has none
/// ends the ladder below it.
fn walk<T: Times>(
    topology: &DeviceTopology,
    executor: &Executor,
    times: &mut T,
    part: CostWalk,
) -> Result<Walked<T::Missing>, Stop<T::Missing>> {
    // Keep decoded kernel bundles pinned for the duration of the walk so
    // `ExecutorCosts::stored` and measurement walks decode each bundle once
    // rather than re-running SHA-256 + deserialization on every point.
    let _planning = seismic::PlanningSession::begin();
    let backend = executor.backend();
    let formats = measured_formats(backend);
    let largest = executor.limits().max_allocation.bytes();
    let chain = chain_element(backend).ok_or_else(|| {
        Stop::Failed(ExecutorCostsError::new(format!(
            "{CHAIN_FORMAT:?} has no resident form on {}",
            backend.as_str()
        )))
    })?;
    let programs = ProgramSet::new(
        backend,
        executor.forms_tensor_operations(),
        Sizes::of(executor),
        formats,
        chain,
        largest,
        &[],
    )?;
    let (routes, placements) = Route::all(topology, executor)?;
    let routes = routes.iter().collect::<Vec<_>>();
    let mut steps = plan(&routes, formats);
    let points = 1 + steps.iter().map(|step| step.points()).sum::<usize>();
    let through = part.through(&steps);
    let walk = Walk {
        copy: programs.walk().copy.identity()?,
        programs,
        cache: largest_cache(topology, executor),
        largest,
        room: rotation_room(routes[0]),
        // What shapes are sized to from records (a history rung, the
        // composition chain): a whole plan's equal part of a job's time. It
        // keys their records, so a start derives it from the same plan and
        // retraces the same points; it is no point's
        // part of a job's time, which follows the job's requests
        // (`Measured::left`).
        point_seconds: MEASUREMENT_SECONDS / points as f64,
        routes,
    };
    let probe = walk.probe(Share::UNFORECAST, times)?;
    let mut read = Read::new(walk.routes.len(), probe);
    let mut pending = false;
    let mut missing = None;
    let mut failures = Vec::new();
    for index in 0..through {
        // The formats' streaming rates are read in the order their pilots
        // price them furthest off ([`Read::overlap`]), once every pilot is
        // read: the order follows from records, so a start retraces it.
        let streamed = |step: &Step| step.streams();
        if streamed(&steps[index]) && (index == 0 || !streamed(&steps[index - 1])) {
            let end = index + steps[index..].iter().take_while(|step| streamed(step)).count();
            steps[index..end]
                .sort_by(|near, far| read.overlap(*far).total_cmp(&read.overlap(*near)));
        }
        let step = steps[index];
        // What the points after it are forecast to take at least, over the
        // whole plan: the whole walk's are standing whenever its required
        // part is.
        let share = match T::MEASURES {
            true => Share::UNFORECAST.before(walk.ahead(&steps[index + 1..], &read)),
            false => Share::UNFORECAST,
        };
        let outcome = walk.step(step, share, &mut read, times);
        // A route other than device storage's first, which every step but
        // its own weight rates reads, is done with after its last of them.
        if let Step::WeightRate(route, _, _) = step {
            let later = |later: &Step| matches!(later, Step::WeightRate(other, _, _) if *other == route);
            if route != 0 && !steps[index + 1..].iter().any(later) {
                times.done_with(walk.routes[route].route);
            }
        }
        match outcome {
            Ok(()) => {}
            Err(stop) => {
                if let Step::Rung(layout, _) = step {
                    read.ladder_mut(layout).ended = true;
                }
                match stop {
                    Stop::Missing(key) => {
                        pending = true;
                        if step.required() && missing.is_none() {
                            missing = Some(key);
                        }
                    }
                    Stop::Failed(error) => {
                        read.unobtainable.extend(step.unobtainable(&walk, Cannot::Failed, &error));
                        failures.push(failed(&step.to_string())(&error));
                    }
                    // The point's own outcome reports it.
                    Stop::Point(error) => read.unobtainable.extend(step.unobtainable(&walk, Cannot::Point, &error)),
                    Stop::Expired => {}
                    // Logical device is dead: abort the walk immediately so no subsequent
                    // points are attempted or have their AttemptMarkers poisoned.
                    Stop::DeviceLost(error) => return Err(Stop::DeviceLost(error)),
                }
            }
        }
    }
    Ok(Walked {
        costs: read.costs(&walk, placements)?,
        pending,
        missing,
        failures,
    })
}

/// The points `part` of the walk on `executor` visits, its probe among
/// them: what a job counts of it ahead ([`Measured::left`]).
pub(super) fn walk_points(topology: &DeviceTopology, executor: &Executor, part: CostWalk) -> Result<usize, ExecutorCostsError> {
    let (routes, _) = Route::all(topology, executor)?;
    let routes = routes.iter().collect::<Vec<_>>();
    let steps = plan(&routes, measured_formats(executor.backend()));
    Ok(1 + steps[..part.through(&steps)].iter().map(|step| step.points()).sum::<usize>())
}

/// How far a job walks the plan ([`plan`]): to its last figure the costs
/// require ([`Required`]), which every load waits for once per machine, so
/// the figures a streamed load's bank is priced by (the model store's read
/// line, the device's convert) are measured next, ahead of the figures
/// priced closer without them; or the whole plan, those read already
/// loaded from their records. Ordered as walked: the required figures
/// first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum CostWalk {
    Required,
    Whole,
}

impl CostWalk {
    /// The steps of `steps` it walks: those through its last required one,
    /// or all.
    fn through(self, steps: &[Step]) -> usize {
        match self {
            Self::Required => steps.iter().rposition(|step| step.required()).map_or(0, |last| last + 1),
            Self::Whole => steps.len(),
        }
    }
}

/// What every step of a walk reads from: the executor's programs, its
/// routes (device storage's first route first: where the figures not of a
/// route, the matrix throughputs, the history costs and the composition
/// chain, are measured, as a load's weights and history are allocated
/// first), the largest cache serving them and the largest allocation, what
/// a history rotation may take, and a point's share of the job.
struct Walk<'r> {
    programs: ProgramSet,
    copy: KernelIdentity,
    routes: Vec<&'r Route>,
    cache: u64,
    largest: u64,
    room: u64,
    point_seconds: f64,
}

/// What a history rotation along `route` may take: an eighth of `route`'s
/// static capacity ([`ROTATION_SHARE`]).
fn rotation_room(route: &Route) -> u64 {
    route.capacity / ROTATION_SHARE
}

/// What a walk has read so far, step by step: its probe, and every other
/// figure where read.
struct Read {
    probe: WeightRate,
    /// The activation dtype's rate along each route after the probe's, the
    /// `i`th the route at index `i + 1`.
    activation: Vec<Option<WeightRate>>,
    /// The other formats' rates along each route, by index.
    formats: Vec<Vec<(Element, FormatRates)>>,
    launch: Option<Timing>,
    waited: Option<Timing>,
    queued: Option<Timing>,
    dense: Ladder,
    affine: Ladder,
    chain: Option<ChainRead>,
    activation_matrix: Option<MatrixCosts>,
    decode_line: Option<DecodeLine>,
    matrices: Vec<(Element, MatrixCosts)>,
    /// The steps that ended without a figure ([`Unobtainable`]).
    unobtainable: Vec<Unobtainable>,
}

/// A history layout's ladder as the walk has read it.
#[derive(Default)]
struct Ladder {
    /// Whether its calls rotate through the sets that span the cache, once
    /// its pilot is read ([`UNROTATED`]).
    rotated: Option<bool>,
    /// The rungs read, the `i`th at [`HISTORY_DEPTHS`]`[i]` tokens.
    rungs: Vec<MeasuredCost>,
    /// Whether no deeper rung is read.
    ended: bool,
}

impl Read {
    fn new(routes: usize, probe: WeightRate) -> Self {
        Self {
            probe,
            activation: vec![None; routes - 1],
            formats: vec![Vec::new(); routes],
            launch: None,
            waited: None,
            queued: None,
            dense: Ladder::default(),
            affine: Ladder::default(),
            chain: None,
            activation_matrix: None,
            decode_line: None,
            matrices: Vec::new(),
            unobtainable: Vec::new(),
        }
    }

    /// `layout`'s ladder, a measured layout's ([`HISTORY_LAYOUTS`]).
    fn ladder(&self, layout: KvCodec) -> &Ladder {
        match layout {
            KvCodec::Dense => &self.dense,
            KvCodec::AffineK8V4 => &self.affine,
            KvCodec::RotatedK4V4 => unreachable!("no step reads a layout no entry reads"),
        }
    }

    /// [`Self::ladder`], to read into.
    fn ladder_mut(&mut self, layout: KvCodec) -> &mut Ladder {
        match layout {
            KvCodec::Dense => &mut self.dense,
            KvCodec::AffineK8V4 => &mut self.affine,
            KvCodec::RotatedK4V4 => unreachable!("no step reads a layout no entry reads"),
        }
    }

    /// How far `step`'s format's pilot may price its streaming rate off: its
    /// arithmetic's time over its bytes' time from memory, the smaller over
    /// the larger. Its pilot prices a call at the larger of the two, as if
    /// they overlapped wholly, which a call taking both in turn reads up to
    /// twice as long as where they are alike (a GB10's CPU read Q8_0 models
    /// 42% slower than its pilot priced them, 2026-10-22), and within the
    /// smaller part of it where one dominates. A format whose pilot was not
    /// read has no rate to read.
    fn overlap(&self, step: Step) -> f64 {
        let Step::WeightRate(index, format, Pass::Rate) = step else {
            unreachable!("only streaming rates are ordered")
        };
        let stream = self.stream(index);
        self.formats[index]
            .iter()
            .find(|(read, _)| *read == format)
            .map_or(0., |(_, rates)| {
                let pilot = rates.pilot.bytes_per_second.value;
                pilot.min(stream) / pilot.max(stream)
            })
    }

    /// The activation dtype's rate along the route at `index`: the rate
    /// memory streams it at, the probe's along device storage's first route
    /// and wherever none was read ([`ExecutorCosts::route_rate`]).
    fn stream(&self, index: usize) -> f64 {
        index
            .checked_sub(1)
            .and_then(|other| self.activation[other].as_ref())
            .unwrap_or(&self.probe)
            .bytes_per_second
            .value
    }

    /// The costs of what the walk read, or the figures they require that
    /// it did not read ([`Required`]).
    fn costs(
        self,
        walk: &Walk<'_>,
        placements: Placements,
    ) -> Result<Result<ExecutorCosts, Vec<Required>>, ExecutorCostsError> {
        let unread = [
            (self.launch.is_none(), Required::Launch),
            (self.waited.is_none() || self.queued.is_none(), Required::Step),
            (self.chain.is_none(), Required::Composition),
        ]
        .into_iter()
        .filter_map(|(unread, figure)| unread.then_some(figure))
        .collect::<Vec<_>>();
        let (Some(launch), Some(waited), Some(queued), Some(chain)) = (self.launch, self.waited, self.queued, self.chain) else {
            return Ok(Err(unread));
        };
        // A run's device time is its calls' (the launch cost is its share
        // of one); its host time beyond it is the step cost, whose interval
        // is the host time's beyond the median device time, clamped at zero
        // against cross-run jitter or pipelined overlap.
        let device = launch.median;
        let mut formats = self.formats.into_iter();
        Ok(Ok(ExecutorCosts {
            first: RouteCosts {
                route: walk.routes[0].route,
                activation: self.probe,
                formats: formats.next().expect("the walk has device storage's first route"),
            },
            routes: walk.routes[1..]
                .iter()
                .zip(self.activation)
                .zip(formats)
                .map(|((route, activation), formats)| RouteCosts {
                    route: route.route,
                    activation,
                    formats,
                })
                .collect(),
            placements,
            activation_matrix: self.activation_matrix,
            decode_line: self.decode_line,
            matrices: self.matrices,
            dense: HistoryCosts::new(KvCodec::Dense, self.dense.rungs)?,
            affine: HistoryCosts::new(KvCodec::AffineK8V4, self.affine.rungs)?,
            chain: chain.cost(&walk.programs)?,
            launch_seconds: MeasuredCost {
                value: launch.median / GRAPH_CALLS as f64,
                interval: launch
                    .interval
                    .map(|(low, high)| (low / GRAPH_CALLS as f64, high / GRAPH_CALLS as f64)),
                samples: launch.samples,
            },
            step_pipelined_seconds: MeasuredCost::beyond(queued, device),
            step_round_trip_seconds: MeasuredCost::beyond(waited, device),
            unobtainable: self.unobtainable,
        }))
    }
}

impl Walk<'_> {
    /// What the points of `later` are forecast to take at least, from what
    /// `read` holds, each where the walk forecasts it: what a point's part
    /// of the standing points' budget leaves them ([`Measured::within`]).
    fn ahead(&self, later: &[Step], read: &Read) -> Forecast {
        later.iter().fold(Forecast::NONE, |ahead, &step| match self.forecast(step, read) {
            Some(forecast) => ahead.then(forecast),
            None => ahead,
        })
    }

    /// What reading `step` is forecast to take, from what `read` holds,
    /// where the walk forecasts it: a format's streaming rate and matrix
    /// throughput once its pilot is read, the composition chain once the
    /// probe is, and a rung its ladder reaches once one below it is. A
    /// forecast whose figures cannot be sized is none here: reading its step
    /// reports why.
    fn forecast(&self, step: Step, read: &Read) -> Option<Forecast> {
        match step {
            Step::WeightRate(index, format, Pass::Rate) if format != Element::bf16() => {
                self.streaming(index, format, read).ok().flatten().map(|(_, forecast)| forecast)
            }
            Step::Matrix(format) => self.throughput(format, read).ok().flatten(),
            Step::Chain => self.chain_shape(read).ok().map(|shape| shape.forecast),
            // A rung no rung below forecasts may have its pilot unread.
            Step::Rung(layout, rung) => match read.ladder(layout) {
                ladder if ladder.rungs.is_empty() => None,
                ladder => match self.reach(layout, rung, ladder) {
                    Ok(Reach::Reads { forecast, .. }) => forecast,
                    Ok(Reach::Ends) | Err(_) => None,
                },
            },
            Step::WeightRate(..) | Step::Launch(_) | Step::DecodeLine => None,
        }
    }

    /// How `format`'s streaming rate along the route at `index` is read,
    /// once its pilot is (none before): whether its calls rotate, where its
    /// bytes' time from memory, at the rate memory streams them, is over
    /// [`UNROTATED`] of its pilot's call; and its forecast, a call at the
    /// slower of its pilot's rate and memory's, a pass at its sets' calls.
    fn streaming(&self, index: usize, format: Element, read: &Read) -> Result<Option<(bool, Forecast)>, ExecutorCostsError> {
        let stream = read.stream(index);
        let Some((_, rates)) = read.formats[index].iter().find(|(read, _)| *read == format) else {
            return Ok(None);
        };
        let pilot = rates.pilot.bytes_per_second.value;
        let rotated = pilot / stream > UNROTATED;
        let bytes = expand_weight_bytes(format, rates.pilot.features)?;
        let sets = weight_sets(self.cache, self.routes[index].capacity, bytes, rotated);
        let call = bytes as f64 / pilot.min(stream);
        Ok(Some((rotated, Forecast { pass: call * sets as f64 })))
    }

    /// What `format`'s matrix throughput is forecast to take, once its pilot
    /// is read along device storage's first route (none before, nor for the
    /// activation dtype's, which has no pilot): a call at its matrix rows
    /// times its pilot's one-row call, about what a CPU takes
    /// ([`ExecutorCosts::matrix_flops`]) and more than a GPU.
    fn throughput(&self, format: Element, read: &Read) -> Result<Option<Forecast>, ExecutorCostsError> {
        let Some((_, rates)) = read.formats[0].iter().find(|(read, _)| *read == format) else {
            return Ok(None);
        };
        let rows = Rows::Matrix.count(self.programs.walk().sizes) as f64;
        let pass = rows * call_seconds(format, &rates.pilot);
        Ok(Some(Forecast { pass }))
    }

    /// The probe ([`Step::probe`]): the activation dtype's rate along device
    /// storage's first route, rotating through the sets that span the cache.
    fn probe<T: Times>(&self, share: Share, times: &mut T) -> Result<WeightRate, Stop<T::Missing>> {
        weight_rate(
            &self.programs,
            Element::bf16(),
            self.routes[0],
            self.cache,
            true,
            times,
            share.bounded().for_probe(),
        )
    }

    /// Read `step` into `read`.
    fn step<T: Times>(
        &self,
        step: Step,
        share: Share,
        read: &mut Read,
        times: &mut T,
    ) -> Result<(), Stop<T::Missing>> {
        match step {
            Step::WeightRate(index, format, pass) => {
                let route = self.routes[index];
                let rate = |rotated, times: &mut T, share| {
                    weight_rate(
                        &self.programs,
                        format,
                        route,
                        self.cache,
                        rotated,
                        times,
                        share,
                    )
                };
                if format == Element::bf16() {
                    // The plan reads the probe's route's rate as the probe.
                    read.activation[index - 1] = Some(rate(true, times, share)?);
                    return Ok(());
                }
                match pass {
                    Pass::Pilot => {
                        let pilot = rate(false, times, share)?;
                        read.formats[index].push((
                            format,
                            FormatRates {
                                pilot,
                                streamed: None,
                            },
                        ));
                    }
                    Pass::Rate => {
                        // A format whose pilot was not read has no rates.
                        let Some((rotated, forecast)) = self.streaming(index, format, read)? else {
                            return Ok(());
                        };
                        let streamed = rate(rotated, times, share.forecast(forecast))?;
                        let (_, rates) = read.formats[index]
                            .iter_mut()
                            .find(|(read, _)| *read == format)
                            .expect("a format streamed has its pilot read");
                        rates.streamed = Some(streamed);
                    }
                }
            }
            Step::Launch(timing) => {
                let measured =
                    launch_graph_point(times, &self.programs, &self.copy, timing, share)?;
                *match timing {
                    GraphTiming::Device => &mut read.launch,
                    GraphTiming::Waited => &mut read.waited,
                    GraphTiming::Queued => &mut read.queued,
                } = Some(measured);
            }
            Step::Rung(layout, rung) => {
                let activation_rate = read.stream(0);
                let ladder = read.ladder_mut(layout);
                match layout.spec(DType::BF16, 1, 1).encoding() {
                    HistoryEncoding::Dense => self.rung::<attention_decode::Entry, _>(
                        layout,
                        rung,
                        ladder,
                        activation_rate,
                        times,
                        share,
                    )?,
                    HistoryEncoding::Affine => self.rung::<attention_decode_k8v4::Entry, _>(
                        layout,
                        rung,
                        ladder,
                        activation_rate,
                        times,
                        share,
                    )?,
                    HistoryEncoding::Unsupported => {
                        unreachable!("every measured layout has a native attention entry")
                    }
                }
            }
            Step::Chain => read.chain = Some(self.chain(read, times, share)?),
            Step::Matrix(format) => {
                let share = match self.throughput(format, read)? {
                    Some(forecast) => share.forecast(forecast),
                    None => share,
                };
                let matrix = matrix(
                    &self.programs,
                    format,
                    self.routes[0],
                    times,
                    share,
                )?;
                if format == Element::bf16() {
                    read.activation_matrix = Some(matrix);
                } else {
                    read.matrices.push((format, matrix));
                }
            }
            Step::DecodeLine => {
                read.decode_line = Some(decode_line(&self.programs, self.routes[0], times, share)?);
            }
        }
        Ok(())
    }
}

impl Walk<'_> {
    /// The composition chain over the dense history's first rung: its
    /// device time, and its layers. Its layers cycle through as many sets of
    /// weights and history as span the cache ([`rotation_sets`]), as many as
    /// the rotation's room holds and a step's calls take at most, so each
    /// reads them from memory as a model's layers do: one set of weights and
    /// history the cache holds runs a chain faster than a model runs (a
    /// GB10's CPU composed one set's layers at 0.855 of their calls alone,
    /// where a 4B model decoded at 1.11 of its calls' price, 2026-10-23).
    fn chain<T: Times>(
        &self,
        read: &Read,
        times: &mut T,
        share: Share,
    ) -> Result<ChainRead, Stop<T::Missing>> {
        let programs = &self.programs;
        let chain_format = programs.walk().chain;
        let device_route = self.routes[0];
        let depth = HISTORY_DEPTHS[0];
        let (features, expand_chain) = programs.expand(chain_format);
        let kernels = vec![
            expand_chain.identity()?,
            programs.walk().dense.identity()?,
            programs.walk().output.identity()?,
            self.copy.clone(),
        ];
        let ChainShape { sets, layers, forecast } = self.chain_shape(read)?;
        let timing = times.time(
            PointSpec::new(
                kernels,
                &[("calls", layers * CHAIN_LAYER_CALLS as u64), ("rows", 1)],
                &[("depth", depth), ("sets", sets)],
            ),
            programs,
            &mut |charges: &seismic::Charges, formed: &Programs, backings: &mut Backings| {
                let kernels = ChainKernels::of(formed, chain_format)?;
                let operands = ChainOperands::new(
                    charges,
                    backings,
                    chain_format,
                    features,
                    device_route,
                    depth,
                    sets,
                )
                .map_err(Unformed::Now)?;
                composition_chain(&charges.device(), kernels, &operands, layers as usize)
                    .and_then(|chain| chain.point(charges, GraphTiming::Device))
                    .map_err(Unformed::Now)
            },
            share.forecast(forecast).bounded(),
        )?;
        Ok(ChainRead { timing, layers })
    }

    /// The composition chain's shape as `read` sizes it ([`Self::chain`]):
    /// its sets, its layers and its forecast.
    fn chain_shape(&self, read: &Read) -> Result<ChainShape, ExecutorCostsError> {
        let chain_format = self.programs.walk().chain;
        let depth = HISTORY_DEPTHS[0];
        let (features, _) = self.programs.expand(chain_format);
        // A layer's time as the walk's records price it: its projections'
        // weights at the activation dtype's rate (a forecast, which an
        // M4 Max's Q4_K rate meets within 2%), its attention at the dense
        // history's line, and its copy a launch, each priced as the costs
        // price it where unread.
        let stream = read.stream(0);
        let dense = HistoryCosts::new(KvCodec::Dense, read.dense.rungs.clone())?;
        let launch = read
            .launch
            .map_or(0., |device| device.median / GRAPH_CALLS as f64);
        let weight_bytes = expand_weight_bytes(chain_format, features)?
            + chain_format
                .canonical_byte_len(&[HIDDEN, features])
                .map_err(|error| failed("dense_output weights")(&error))?;
        let history_bytes = AttendCase::operand(KvCodec::Dense, depth, 1)?.bytes()?;
        let line = dense.ladder().line(depth as f64, stream);
        let layer = weight_bytes as f64 / stream
            + line.fixed_seconds
            + (depth * token_bytes(KvCodec::Dense)?) as f64 * line.seconds_per_byte
            + launch;
        let most = (GRAPH_CALLS / CHAIN_LAYER_CALLS) as u64;
        let sets = rotation_sets(self.cache, weight_bytes + history_bytes)
            .min(self.room / (weight_bytes + history_bytes))
            .clamp(1, most);
        // As many layers as a run holds that leaves a point's share of the
        // job twice the fewest samples that bound a median, at least the
        // sets' and at most a step's calls: room for its leads and for the
        // readings past the fewest a wide spread takes.
        let run = self.point_seconds
            / (2 * seismic::measure::fewest_bounding(crate::SEARCH_SETTINGS.error_rate)) as f64;
        let layers = ((run / layer) as u64).clamp(sets, most);
        Ok(ChainShape {
            sets,
            layers,
            forecast: Forecast { pass: layer * layers as f64 },
        })
    }
}

/// The composition chain's shape ([`Walk::chain_shape`]): the sets of
/// weights and history its layers cycle through, its layers, and what
/// reading it is forecast to take.
struct ChainShape {
    sets: u64,
    layers: u64,
    forecast: Forecast,
}

/// What the composition chain read: its device time over its layers, and
/// the calls of one layer as a decode demand states them
/// ([`ExecutorCosts::composition`]).
#[derive(Clone, Debug, PartialEq)]
pub struct ChainCost {
    pub timing: Timing,
    pub layers: u64,
    pub calls: Vec<Work>,
}

/// What the composition chain's point read: its device time over its
/// layers.
#[derive(Clone, Copy)]
struct ChainRead {
    timing: Timing,
    layers: u64,
}

impl ChainRead {
    /// The calls of one of its layers of `programs`' chain as a decode
    /// demand states them, at one row: the gate/up projection, the
    /// attention over its dense history, the down projection and the copy.
    /// Their rows' bytes, a few kilobytes against the weights' megabytes,
    /// are none.
    fn layer(programs: &ProgramSet) -> Result<[Work; CHAIN_LAYER_CALLS], ExecutorCostsError> {
        let format = programs.walk().chain;
        let (features, _) = programs.expand(format);
        let output = format
            .canonical_byte_len(&[HIDDEN, features])
            .map_err(|error| failed("dense_output weights")(&error))?;
        Ok([
            Work {
                weights: vec![Bytes {
                    format: format_of(format),
                    bytes: expand_weight_bytes(format, features)?,
                }],
                row_flops: vec![Flops {
                    format: format_of(format),
                    flops: 2 * 2 * features * HIDDEN,
                }],
                ..Work::default()
            },
            Work {
                history: Some(HistoryRead {
                    layout: Some(layout_of(KvCodec::Dense)),
                    bytes_per_token: token_bytes(KvCodec::Dense)?,
                    flops_per_token: 2 * KV_HEADS * GROUP * (2 * HEAD_WIDTH),
                    window: None,
                }),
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
        ])
    }

    /// The composition ratio: the chain's time over its calls' as `costs`
    /// price them alone, the chain of `programs` (`seismic::measure::pricing::calls_seconds`), so a step
    /// priced from the same costs is scaled to what composing its calls
    /// takes.
    /// The chain's cost: its timing and one layer's calls of `programs`.
    fn cost(&self, programs: &ProgramSet) -> Result<ChainCost, ExecutorCostsError> {
        Ok(ChainCost { timing: self.timing, layers: self.layers, calls: Self::layer(programs)?.to_vec() })
    }
}

/// The weight rate of `format` along `route`: its `dense_expand` program at
/// one row, its calls rotating through the sets that span the cache where
/// `rotated`, else over one argument set.
fn weight_rate<T: Times>(
    programs: &ProgramSet,
    format: Element,
    route: &Route,
    cache: u64,
    rotated: bool,
    times: &mut T,
    share: Share,
) -> Result<WeightRate, Stop<T::Missing>> {
    let (features, formation) = programs.expand(format);
    let bytes = expand_weight_bytes(format, features)?;
    let sets = weight_sets(cache, route.capacity, bytes, rotated);
    let timing = times.time(
        PointSpec::new(
            vec![formation.identity()?],
            &[("rows", 1)],
            &weight_point(features, sets, route),
        ),
        programs,
        &mut calls::<dense_expand::Entry, _>(
            move |formed: &Programs| formed.expand(format, Rows::Decode),
            move |charges, backings| {
                ExpandCase::new(charges, backings, format, route, 1, features, sets)
            },
            ExpandCase::args,
        ),
        // Host memory is timed with no compile sharing the host.
        match route.storage {
            Storage::Device => share,
            _ => share.on_host(),
        },
    )?;
    Ok(WeightRate {
        bytes_per_second: MeasuredCost::rate(bytes as f64, &timing),
        features,
    })
}

/// The part of a route's static capacity that a weight-rate rotation may take
/// at most: a quarter of the route's capacity, so small-memory GPUs or
/// low-RAM iGPUs never request a 1 GiB rotation that exceeds what their heap
/// can hold, while any `>= 4.5 GiB` route still spans the full
/// `CACHE_MULTIPLE * UNREPORTED_CACHE` (1 GiB).
const WEIGHT_ROTATION_SHARE: u64 = 4;

/// The argument sets a weight rate's calls, each reading `bytes`, take:
/// those that span the cache where `rotated`, bounded by `route_capacity /
/// WEIGHT_ROTATION_SHARE` (at least one set), else one.
fn weight_sets(cache: u64, route_capacity: u64, bytes: u64, rotated: bool) -> u64 {
    if !rotated {
        return 1;
    }
    let budget = route_capacity / WEIGHT_ROTATION_SHARE;
    let fit = (budget / bytes.max(1)).max(1);
    rotation_sets(cache, bytes).min(fit)
}

/// The point entries of a `dense_expand` call at F `features` over `sets`
/// argument sets, its weights along `route`.
fn weight_point(features: u64, sets: u64, route: &Route) -> [(&'static str, u64); 4] {
    let [storage, along] = route.point();
    [("features", features), ("sets", sets), storage, along]
}

/// The matrix throughput of weights resident as `format`: its
/// `dense_expand` program at the executor's matrix rows ([`Sizes`]) over
/// one argument set (arithmetic, which a cache does not serve).
fn matrix<T: Times>(
    programs: &ProgramSet,
    format: Element,
    route: &Route,
    times: &mut T,
    share: Share,
) -> Result<MatrixCosts, Stop<T::Missing>> {
    let (features, formation) = programs.expand(format);
    let rows = Rows::Matrix.count(programs.walk().sizes);
    let timing = times.time(
        PointSpec::new(
            vec![formation.identity()?],
            &[("rows", rows)],
            &weight_point(features, 1, route),
        ),
        programs,
        &mut calls::<dense_expand::Entry, _>(
            move |formed: &Programs| formed.expand(format, Rows::Matrix),
            move |charges, backings| {
                ExpandCase::new(charges, backings, format, route, rows, features, 1)
            },
            ExpandCase::args,
        ),
        share,
    )?;
    // A multiply and an add per weight, per row, of the gate and the up
    // projection.
    let flops = 2.0 * 2.0 * (rows * features * HIDDEN) as f64;
    Ok(MatrixCosts {
        flops: MeasuredCost::rate(flops, &timing),
        features,
    })
}

/// The three row counts [`Step::DecodeLine`] times on the chain format's
/// `dense_output` projection to fit its [`DecodeLine`]: spanning both single-
/// tile GEMV (`M = 4, 8`) and `gemv16` (`M = 16`, `VERIFY_ROWS`) so speculative
/// verification (DFlash2 / MTP / n-gram) up to 16 rows is measured directly
/// rather than extrapolated with `row = 0` from `4 -> 8`.
const DECODE_LINE_ROWS: [u64; 3] = [4, 8, 16];

/// Fit a [`DecodeLine`] (`fixed >= 0`, `row >= 0`) from the measured 4-row
/// (`t4`), 8-row (`t8`), and 16-row (`t16`) timings of a projection doing
/// `one_row_flops` FLOPs per row via constrained non-negative OLS
/// (`min_{fixed >= 0, row >= 0} Σ (fixed + row·r_i - t_i/one_row_flops)^2`):
///
/// Models the physical regimes:
/// - Super-linear 4->8 scaling (`t8 > 2 * t4` within the single-tile 4..=8
///   kernel regime): rejected unconditionally unless confidence intervals
///   overlap `2 * hi4 >= lo8`, regardless of whether `t16` pulls the 3-point
///   OLS intercept positive (preventing scalar `gemv8` spills from producing a
///   bogus decode line).
/// - Resolved slope (`row > 0` and `fixed >= 0`): exact OLS over `[4, 8, 16]`,
///   recovering an exact line when linear and capturing the `gemv -> gemv16`
///   step increase at `M = 16` even when `t8 <= t4` inside one 8-row MMA tile.
/// - Flat / tile-quantized across all three (`row <= 0`): KKT constrained
///   solution `row = 0`, `fixed = (t4 + t8 + t16) / (3 * one_row_flops)`.
/// - Negative OLS intercept (`fixed < 0`): returns the KKT zero-intercept fit
///   `fixed = 0`, `row = Σ(r_i · y_i) / Σ(r_i^2)` (either `t8 > 2 * t4` within
///   noise, or a valid `gemv -> gemv16` occupancy transition at `M = 16` where
///   `t8 <= 2 * t4`).
fn fit_decode_line(
    t4: &Timing,
    t8: &Timing,
    t16: &Timing,
    one_row_flops: f64,
) -> Result<DecodeLine, ExecutorCostsError> {
    let valid_interval = |interval: Option<(f64, f64)>| match interval {
        Some((lo, hi)) => lo.is_finite() && hi.is_finite() && lo >= 0.0 && hi >= lo,
        None => true,
    };
    if !t4.median.is_finite()
        || !t8.median.is_finite()
        || !t16.median.is_finite()
        || !valid_interval(t4.interval)
        || !valid_interval(t8.interval)
        || !valid_interval(t16.interval)
        || t4.median <= 0.0
        || t8.median <= 0.0
        || t16.median <= 0.0
        || !one_row_flops.is_finite()
        || one_row_flops <= 0.0
    {
        return Err(ExecutorCostsError::new(format!(
            "decode line inputs are not finite positive numbers (t4={t4:?}, t8={t8:?}, t16={t16:?}, flops={one_row_flops})"
        )));
    }
    if t8.median > 2.0 * t4.median {
        match (t4.interval, t8.interval) {
            (Some((_, hi4)), Some((lo8, _))) if 2.0 * hi4 >= lo8 => {}
            (Some((lo4, hi4)), Some((lo8, hi8))) => {
                return Err(ExecutorCostsError::new(format!(
                    "decode line has super-linear 4->8 scaling beyond measurement noise (4-row [{lo4:.6e}, {hi4:.6e}] s, 8-row [{lo8:.6e}, {hi8:.6e}] s)"
                )));
            }
            _ => {
                return Err(ExecutorCostsError::new(format!(
                    "decode line has super-linear 4->8 scaling with no confidence interval to bound measurement noise (t4={t4:?}, t8={t8:?}, t16={t16:?})"
                )));
            }
        }
    }
    let xs = DECODE_LINE_ROWS.map(|r| r as f64);
    let ys = [
        t4.median / one_row_flops,
        t8.median / one_row_flops,
        t16.median / one_row_flops,
    ];
    let xm = (xs[0] + xs[1] + xs[2]) / 3.0;
    let ym = (ys[0] + ys[1] + ys[2]) / 3.0;
    let sxx: f64 = xs.iter().map(|&x| (x - xm) * (x - xm)).sum();
    let sxy: f64 = xs.iter().zip(&ys).map(|(&x, &y)| (x - xm) * (y - ym)).sum();
    let row = sxy / sxx;
    let fixed = ym - row * xm;
    if !row.is_finite() || !fixed.is_finite() {
        return Err(ExecutorCostsError::new(format!(
            "decode line fit is non-finite (fixed={fixed:.6e} s/FLOP, row={row:.6e} s/FLOP)"
        )));
    }
    if row <= 0.0 {
        return Ok(DecodeLine::new(ym, 0.0));
    }
    if fixed >= 0.0 {
        return Ok(DecodeLine::new(fixed, row));
    }
    let sum_xx: f64 = xs.iter().map(|&x| x * x).sum();
    let sum_xy: f64 = xs.iter().zip(&ys).map(|(&x, &y)| x * y).sum();
    Ok(DecodeLine::new(0.0, sum_xy / sum_xx))
}

/// The decode row line of the chain format's ([`CHAIN_FORMAT`])
/// `dense_output` projection along `route`, fitted from 4, 8, and 16 rows over
/// one argument set.
///
/// Uses the single-projection `dense_output` kernel on the quantized chain
/// format (Q4_K) rather than `dense_expand` (which fuses gate + up) or bf16,
/// reusing the device route's weight backing.
fn decode_line<T: Times>(
    programs: &ProgramSet,
    route: &Route,
    times: &mut T,
    share: Share,
) -> Result<DecodeLine, Stop<T::Missing>> {
    let format = programs.walk().chain;
    let (features, _) = programs.expand(format);
    let identity = programs.walk().output.identity()?;
    let point = weight_point(features, 1, route);
    let [r4, r8, r16] = DECODE_LINE_ROWS;
    let spec = |rows: u64| PointSpec::new(vec![identity.clone()], &[("rows", rows)], &point);
    let build_for = |rows: u64| {
        calls::<dense_output::Entry, _>(
            |formed: &Programs| formed.decode_line(),
            move |charges, backings| OutputCase::new(charges, backings, format, route, rows, features, 1),
            OutputCase::args,
        )
    };
    let flops = 2.0 * (features * HIDDEN) as f64;
    let t4 = times.time(spec(r4), programs, &mut build_for(r4), share)?;
    let t8 = times.time(spec(r8), programs, &mut build_for(r8), share)?;
    let t16 = times.time(spec(r16), programs, &mut build_for(r16), share)?;
    fit_decode_line(&t4, &t8, &t16, flops).map_err(Stop::Point)
}

impl Walk<'_> {
    /// One point of `layout`'s ladder, read through `E`, its history along
    /// device storage's first route, into `ladder`, with history streaming
    /// from memory at `activation_rate`.
    ///
    /// The pilot times the first depth over one argument set: where its
    /// history's bytes, read from memory at the activation rate, are under
    /// [`UNROTATED`] of its time, where they come from cannot move it, and
    /// every rung is timed over one set, each sample one call, the first
    /// rung loading the pilot's record; else each rung rotates through the
    /// sets that span the cache, so its history comes from memory as it
    /// does at the depths estimates read. A rotation takes at most the
    /// walk's room: where the sets that span the cache exceed it, fewer
    /// sets read the rung, some of its bytes perhaps from a cache.
    ///
    /// A rung is read where its plane fits the largest allocation and one
    /// set of it the room, and, above the first, where its call, priced
    /// from the slowest rung below at its depth, fits a point's share of the
    /// job (a deep rung needs few samples, and reading deeper is what prices
    /// deep contexts: a Ryzen 5600X's attention, read to 16K tokens, priced
    /// 24K to 96K 19% slow, 2026-10-22); a rung above the first releases its
    /// rotation once it is timed ([`Times::time_apart`]). The ladder ends at
    /// the first rung it does not read, and its line runs through those it
    /// did ([`HistoryCosts::line`]).
    fn rung<E: Attention, T: Times>(
        &self,
        layout: KvCodec,
        rung: Rung,
        ladder: &mut Ladder,
        activation_rate: f64,
        times: &mut T,
        share: Share,
    ) -> Result<(), Stop<T::Missing>> {
        let Reach::Reads { depth, sets, forecast } = self.reach(layout, rung, ladder)? else {
            ladder.ended = true;
            return Ok(());
        };
        let programs = &self.programs;
        let identity = E::program(programs).identity()?;
        let per_token = token_bytes(layout)?;
        let route = self.routes[0];
        let point = PointSpec::new(
            vec![identity],
            &[("rows", 1)],
            &[("depth", depth), ("sets", sets)],
        );
        let mut build = calls::<E, _>(
            |formed: &Programs| formed.kernel(E::formed(formed)),
            move |charges, backings| AttendCase::new(charges, backings, layout, route, depth, sets),
            E::args,
        );
        let timing = match forecast {
            // A rung above the first.
            Some(forecast) => times.time_apart(point, programs, &mut build, share.forecast(forecast))?,
            None => times.time(point, programs, &mut build, share)?,
        };
        match rung {
            Rung::Pilot => {
                ladder.rotated =
                    Some((depth * per_token) as f64 / activation_rate > UNROTATED * timing.median);
            }
            Rung::Depth(_) => ladder.rungs.push(MeasuredCost::of(&timing)),
        }
        Ok(())
    }

    /// Whether `layout`'s ladder, as `ladder` holds it, reads `rung`
    /// ([`Self::rung`]): not once it ended, nor where the rung's plane
    /// exceeds the largest allocation or one set of it the room, nor, above
    /// the first, where its call, priced from the slowest rung read at its
    /// depth per token of the deepest read, exceeds a point's share of the
    /// job.
    fn reach(&self, layout: KvCodec, rung: Rung, ladder: &Ladder) -> Result<Reach, ExecutorCostsError> {
        if ladder.ended {
            return Ok(Reach::Ends);
        }
        let per_token = token_bytes(layout)?;
        let (index, sets) = match rung {
            Rung::Pilot => (0, 1),
            Rung::Depth(index) => {
                let bytes = HISTORY_DEPTHS[index] * per_token;
                let rotated = ladder
                    .rotated
                    .expect("the plan reads a ladder's pilot before its rungs");
                let sets = if rotated {
                    rotation_sets(self.cache, bytes)
                        .min(self.room / bytes)
                        .max(1)
                } else {
                    1
                };
                (index, sets)
            }
        };
        let depth = HISTORY_DEPTHS[index];
        if largest_plane(layout, depth)? > self.largest || depth * per_token > self.room {
            return Ok(Reach::Ends);
        }
        let forecast = match (rung, ladder.rungs.len()) {
            (Rung::Depth(_), read @ 1..) => {
                let deepest = HISTORY_DEPTHS[read - 1];
                let slowest = ladder
                    .rungs
                    .iter()
                    .map(|cost| cost.value)
                    .fold(0., f64::max);
                let call = slowest * depth as f64 / deepest as f64;
                if call > self.point_seconds {
                    return Ok(Reach::Ends);
                }
                Some(Forecast { pass: call * sets as f64 })
            }
            _ => None,
        };
        Ok(Reach::Reads { depth, sets, forecast })
    }
}

/// Whether a ladder reads a rung ([`Walk::reach`]).
enum Reach {
    /// The ladder ends before it.
    Ends,
    /// It is read at `depth` tokens over `sets` argument sets, forecast
    /// where a rung below it was read: a rung above the first, which
    /// releases its rotation once it is timed ([`Times::time_apart`]).
    Reads { depth: u64, sets: u64, forecast: Option<Forecast> },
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

/// A measurement job's walks on one device ([`super::requests::measure`]):
/// each point of a walk goes to `measure_all`, which loads it from the
/// store or reports it to `attempting`, makes it only when attempted (every
/// walk's kernels formed with the first, [`ProgramSet::form`]), times it at
/// the sustained clock for its part of its time left ([`Measured::within`])
/// or until its median is resolved, and stores its record; `visit` is told
/// what became of each point as soon as it is known. A point reached once
/// the job's time has ended is not begun ([`Outcome::Expired`]) and stays
/// unrecorded; one begun is timed to its end. A walk allocates a route's
/// operands confined to its kind
/// ([`Route::place`]). The walks share
/// the job's kernels and backings, so a point one walk stored another
/// loads.
pub(super) struct Walks<'a, 'd> {
    topology: Arc<DeviceTopology>,
    executor: Executor,
    measured: Measured<'a, 'd>,
}

impl<'a, 'd> Walks<'a, 'd> {
    /// The walks of a job on `device` whose time ends at `deadlines`, its
    /// points allocating through `charges`, of that device; or why its
    /// executor has no records: it is not of its own topology's revision.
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
        let topology = device.topology().clone();
        let executor = device.info().clone();
        let measured = Measured {
            records: Records {
                executor: executor_identity(&topology, &executor)?,
                store,
            },
            measurer,
            device,
            charges,
            attempting,
            program_set,
            programs: std::cell::OnceCell::new(),
            backings: Backings::default(),
            visit,
            deadlines,
            sampled: 0.,
            whose: Whose::Standing,
            bounded: false,
            left: 0,
            ahead: Forecast::NONE,
            device_lost: false,
        };
        Ok(Self { topology, executor, measured })
    }

    /// Whether a point in this job observed a terminal `ExecutionError::DeviceLost`,
    /// requiring the job to abort without attempting any further points on the dead device.
    pub(super) fn device_lost(&self) -> bool {
        self.measured.device_lost
    }

    /// Begin a request's points: `whose` they are, and `left` of theirs
    /// still to visit, its own first among them.
    pub(super) fn begin(&mut self, whose: Whose, left: usize) {
        self.measured.whose = whose;
        self.measured.left = left;
        self.measured.bounded = false;
    }

    /// Sample the points of the request begun to the fewest samples that
    /// bound their medians whatever their part of the time, only the job's
    /// deadline ending one sooner ([`Measure::bounded`]): for a figure whose
    /// interval its reading needs.
    pub(super) fn bounded(&mut self) {
        self.measured.bounded = true;
    }

    /// The records the job stores into.
    pub(super) fn store(&self) -> &'a dyn RecordStore<PointKey> {
        self.measured.records.store
    }

    /// Walk the plan: why the walk ended before its end where no visited
    /// point's outcome says (the probe's kernel identity that cannot be
    /// derived, or a placement the executor lacks), and why a step after
    /// the probe could not be read outside its points' timings (its figure
    /// stays priced).
    pub(super) fn walk(&mut self, part: CostWalk) -> (Option<ExecutorCostsError>, Vec<ExecutorCostsError>) {
        if self.measured.device_lost {
            return (None, Vec::new());
        }
        let walked = walk(&self.topology, &self.executor, &mut self.measured, part);
        // No point after the walk is timed beside a release it began.
        self.measured.backings.settle();
        match walked {
            Ok(walked) => (None, walked.failures),
            Err(Stop::Point(_) | Stop::Expired) => (None, Vec::new()),
            Err(Stop::DeviceLost(error)) => {
                // If `DeviceLost` was observed inside `Measured::tell`, the failing point's
                // `Visit` callback already reported `MeasureFailure::Point`. Only surface an
                // ended-walk error if it originated outside any visited point (e.g. restore).
                let ended = (!self.measured.device_lost).then_some(error);
                self.measured.device_lost = true;
                (ended, Vec::new())
            }
            Err(Stop::Failed(error)) => (Some(error), Vec::new()),
            Err(Stop::Missing(never)) => match never {},
        }
    }

    /// The job's device.
    pub(super) fn device(&self) -> &'d Device {
        self.measured.device
    }

    /// What the job's points allocate through ([`Measured::charges`]).
    pub(super) fn charges(&self) -> &'d seismic::Charges {
        self.measured.charges
    }

    /// Take the point `key` by `make`, on the job's device, under the job's
    /// attempts and its time: a point no timing loop measures. What `make`
    /// returns is stored and told as the walks' records are; why it fails
    /// is told, nothing stored, and the next job attempts it again.
    pub(super) fn record(&mut self, key: PointKey, make: impl FnOnce(&seismic::Charges) -> Result<Record, String>) {
        if self.measured.device_lost {
            return;
        }
        let began = std::time::Instant::now();
        let _ = self.measured.next(0., false);
        let measured = &mut self.measured;
        let store = measured.records.store;
        if measured.deadlines.remaining().is_zero() {
            return measured.tell(key, Outcome::<String, String>::Expired, began, None);
        }
        let (made, record) = match (measured.attempting)(&key) {
            Attempt::Skip(reason) => (None, Ok(Record::Unobtainable { reason })),
            Attempt::Proceed => (Some(std::time::Instant::now()), make(measured.charges)),
        };
        let stored = record.and_then(|record| {
            store.store(&key, &record).map_err(|error| error.to_string())?;
            Ok(record)
        });
        let outcome = match stored {
            Ok(Record::Measured(timing)) => Outcome::Measured(timing),
            Ok(Record::Unobtainable { reason }) => Outcome::Skipped(reason),
            Err(reason) => Outcome::<String, String>::Failed(reason),
        };
        measured.tell(key, outcome, began, made);
    }

    /// The job's executor's identity, every point's key's.
    pub(super) fn identity(&self) -> Identity {
        self.measured.records.executor.clone()
    }

    /// Time a convert point under `key`, consuming `form`'s kernel from the
    /// job's single `ProgramSet` worker-pool formation, its record kept in
    /// `store`. Returns whether the point was freshly measured.
    ///
    /// Holds parallel shader formation (`quiet(true)`) while timing because
    /// `routed_land` reads host-shared control words under `system_scope`
    /// fences, which contend with concurrent Metal shader compiles on unified
    /// memory.
    pub(super) fn time_convert_in<F>(
        &mut self,
        key: PointKey,
        form: &ConvertForm,
        store: &dyn RecordStore<PointKey>,
        build: F,
    ) -> bool
    where
        F: FnOnce(&NativeKernel<routed_land::Entry>) -> Result<Point, ExecutorCostsError>,
    {
        if self.measured.device_lost {
            return false;
        }
        let began = std::time::Instant::now();
        let (how, ends) = self.measured.next(0., false);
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
                let point = build(kernel).map_err(Unformed::Now)?;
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

    /// Time the device point `build` makes under `key`, as the job times a
    /// walk's: its record loaded, or attempted and measured for its part of
    /// its time left, and stored. A point that touches the host (`host`:
    /// it reads host memory) is timed with no program of the walks forming
    /// beside it ([`Programs::quiet`]).
    pub(super) fn time<F>(&mut self, key: PointKey, host: bool, build: F)
    where
        F: FnOnce() -> Result<Point, Unformed<ExecutorCostsError>>,
    {
        let store = self.measured.records.store;
        let _ = self.time_in(key, host, store, build);
    }

    /// [`Self::time`], its record kept in `store` (the job's,
    /// [`Self::store`], or one that guards it). Returns whether the point was
    /// freshly measured.
    pub(super) fn time_in<F>(&mut self, key: PointKey, host: bool, store: &dyn RecordStore<PointKey>, build: F) -> bool
    where
        F: FnOnce() -> Result<Point, Unformed<ExecutorCostsError>>,
    {
        if self.measured.device_lost {
            return false;
        }
        let began = std::time::Instant::now();
        let (how, ends) = self.measured.next(0., false);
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

    /// A hold on the walks' formation, where one is forming, for a point
    /// begun ([`Programs::quiet`]).
    fn quiet(programs: &std::cell::OnceCell<Formed>, host: bool) -> Option<Quiet> {
        programs.get().and_then(|formed| formed.programs.quiet(host))
    }

    /// Time the host point `build` makes under `key` (work on the host's
    /// CPUs, which holds no clock), as [`Self::time`] times a device's,
    /// with no program of the walks forming beside it. Returns whether the
    /// point was freshly measured.
    pub(super) fn time_host<W, F>(&mut self, key: PointKey, build: F) -> bool
    where
        W: seismic::measure::Work<Error = String, Clock = ()>,
        F: FnOnce() -> Result<W, Unformed<ExecutorCostsError>>,
    {
        let store = self.measured.records.store;
        self.time_host_in(key, store, build)
    }

    /// [`Self::time_host`], its record kept in `store`. Returns whether the
    /// point was freshly measured.
    pub(super) fn time_host_in<W, F>(&mut self, key: PointKey, store: &dyn RecordStore<PointKey>, build: F) -> bool
    where
        W: seismic::measure::Work<Error = String, Clock = ()>,
        F: FnOnce() -> Result<W, Unformed<ExecutorCostsError>>,
    {
        let began = std::time::Instant::now();
        let (how, ends) = self.measured.next(0., false);
        let measured = &mut self.measured;
        let programs = &measured.programs;
        let (mut quiet, mut made) = (None, None);
        let mut clocks = seismic::measure::HeldClocks::new(crate::SEARCH_SETTINGS.error_rate, crate::MIN_SAMPLE_SECONDS);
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

    /// What the walks' points were made in and from, which the job's caller
    /// releases once it has reported the job.
    pub(super) fn held(self) -> Held {
        // No point is read from here: the formation ends with its compiles
        // running rather than with the job's time.
        if let Some(formed) = self.measured.programs.get() {
            formed.programs.formation.close();
        }
        Held {
            _backings: self.measured.backings,
            _programs: self.measured.programs.into_inner(),
        }
    }
}

/// What `store`'s records give `executor` of the walk
/// ([`ExecutorCosts::stored`]).
pub(super) fn retraced(
    topology: &DeviceTopology,
    executor: &Executor,
    store: &dyn RecordStore<PointKey>,
) -> Result<StoredCosts, ExecutorCostsError> {
    let mut stored = Retraced {
        records: Records {
            executor: executor_identity(topology, executor)?,
            store,
        },
        read: Vec::new(),
    };
    // A failure outside a point's timing, which leaves its figure
    // derived, is the job's to report: it recurs at each of its walks.
    match walk(topology, executor, &mut stored, CostWalk::Whole) {
        Ok(Walked { costs: Ok(costs), pending, .. }) => Ok(StoredCosts::Complete {
            costs,
            records: stored.read,
            pending,
        }),
        Ok(Walked { costs: Err(_), missing: Some(key), .. }) => Ok(StoredCosts::Missing(key)),
        // A required figure unread where every point is recorded: one whose
        // point is recorded unobtainable, so no estimate is had on this
        // executor, or one past a failure outside a point's timing, which
        // the error names, as it is the cause.
        Ok(Walked { costs: Err(unread), missing: None, failures, .. }) => Err(ExecutorCostsError::new(match failures.as_slice() {
            [] => format!("the executor's costs require {unread:?}, which cannot be measured on it"),
            failures => format!(
                "the executor's costs require {unread:?}, unread past its walk's failures: {}",
                failures.iter().map(ToString::to_string).collect::<Vec<_>>().join("; ")
            ),
        })),
        Err(Stop::Missing(key)) => Ok(StoredCosts::Missing(key)),
        Err(Stop::Point(error) | Stop::Failed(error)) => Err(error),
        Err(Stop::Expired) => unreachable!("timings from records alone have no deadline"),
        Err(Stop::DeviceLost(_)) => unreachable!("timings from records alone never lose a device"),
    }
}

impl ExecutorCosts {
    /// The costs `store`'s records give `executor`, retracing the walk the job
    /// measures and measuring nothing (forming nothing): complete once the
    /// probe is stored ([`Step::probe`]), pending while a later point no
    /// record holds is still to be measured (its figure priced meanwhile),
    /// and otherwise missing the probe (never attempted, or not to its end).
    /// Another point recorded unobtainable leaves its figure priced; the
    /// probe recorded so fails the costs, as does a record store that cannot
    /// be read.
    pub fn stored(
        topology: &DeviceTopology,
        executor: &Executor,
        store: &dyn RecordStore<PointKey>,
    ) -> Result<StoredCosts, ExecutorCostsError> {
        retraced(topology, executor, store)
    }

    /// The most a job's points lay out in `executor`'s device storage at
    /// once, which a job beside a resident model claims of that model's
    /// memory first: along each route of the walk whose store is device
    /// storage's (a host-backed route lays out in host memory), its backing
    /// ([`Backings`]) holds the most any point there lays out. A point lays
    /// out a rotation of argument sets each of at most the walk's largest
    /// set (a format's two weights, or the composition chain's weights and
    /// first rung of history), as many as span [`CACHE_MULTIPLE`] times its
    /// largest cache beyond one set, at least two ([`rotation_sets`]); or,
    /// along device storage's first route alone, where the history ladders
    /// run, a rung's rotation within the walk's room ([`rotation_room`]).
    /// Beside them, the job's worker's own bytes there, its runtime and the programs it prepares
    /// (`measurement_process_bytes`), which hold the same room.
    pub fn room(topology: &DeviceTopology, executor: &Executor) -> Result<u64, ExecutorCostsError> {
        let (backings, kernels) = Self::backings(topology, executor)?;
        let process = crate::planning::measurement_process_bytes(
            executor.backend(),
            Some(executor.driver()),
            kernels,
            topology.shared_ranges_lie_in_device_memory(executor),
        )
        .map_err(ExecutorCostsError::new)?;
        Ok(backings + process)
    }

    /// What the walk's points lay out in device memory at once, the room's
    /// backings ([`Self::room`]), with the count of kernels the job
    /// prepares for them.
    fn backings(
        topology: &DeviceTopology,
        executor: &Executor,
    ) -> Result<(u64, u64), ExecutorCostsError> {
        let backend = executor.backend();
        let largest = executor.limits().max_allocation.bytes();
        let chain = chain_element(backend).ok_or_else(|| {
            ExecutorCostsError::new(format!("{CHAIN_FORMAT:?} has no resident form on {}", backend.as_str()))
        })?;
        let converts = match topology.shared_ranges_lie_in_device_memory(executor) {
            true => u64::from(ConvertForm::reference(backend)?.is_some()),
            false => 0,
        };
        let sizes = Sizes::of(executor);
        let formats = measured_formats(backend);
        let (routes, _) = Route::all(topology, executor)?;
        let weights = formats
            .iter()
            .map(|&format| {
                let f = features(sizes, format, largest)?;
                expand_weight_bytes(format, f)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let chain_features = features(sizes, chain, largest)?;
        let chain_set = expand_weight_bytes(chain, chain_features)?
            + chain
                .canonical_byte_len(&[HIDDEN, chain_features])
                .map_err(|error| failed("dense_output weights")(&error))?
            + AttendCase::operand(KvCodec::Dense, HISTORY_DEPTHS[0], 1)?.bytes()?;
        let set = weights.into_iter().fold(chain_set, u64::max);
        let cache = largest_cache(topology, executor);
        let route_rotation = |route: &Route| {
            let span = CACHE_MULTIPLE * cache + 2 * set;
            span.min((route.capacity / WEIGHT_ROTATION_SHARE).max(set))
        };
        let store = |route: &Route| {
            topology
                .access_path(route.along[0])
                .expect("a placement's paths belong to its topology")
                .store()
        };
        // The other routes in device storage's store each hold a rotation.
        let device = store(&routes.device);
        let others: u64 = routes
            .others
            .iter()
            .filter(|route| store(route) == device)
            .map(&route_rotation)
            .sum();
        let backings = route_rotation(&routes.device).max(rotation_room(&routes.device)) + others;
        let kernels = WalkPrograms::kernel_count(formats.len()) + converts;
        Ok((backings, kernels))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A host route whose activation rate no record can give is named, and
    /// one merely unrecorded is not: the second is pending, the first never
    /// ends ([`ExecutorCosts::unobtainable_along`]).
    #[test]
    fn a_host_route_that_cannot_be_read_is_named() {
        let (device, link) = (super::super::synthetic::kind(0), super::super::synthetic::kind(1));
        let mut costs = super::super::synthetic::costs();
        costs.placements.host = Placement { first: device, rest: vec![link] };
        costs.routes = vec![RouteCosts { route: link, activation: None, formats: Vec::new() }];
        assert!(!costs.reads_along(Storage::Host));
        assert!(costs.unobtainable_along(Storage::Host).is_none(), "unrecorded is pending, not unobtainable");
        costs.unobtainable = vec![Unobtainable {
            figure: Derived::ActivationRate(link),
            step: "probe".into(),
            cannot: Cannot::Point,
            reason: "recorded unobtainable".into(),
        }];
        let unread = costs.unobtainable_along(Storage::Host).expect("the host route is named");
        assert_eq!(unread.figure, Derived::ActivationRate(link));
        assert!(unread.to_string().contains("recorded unobtainable"));
    }

    /// A point that touches the host holds the formation between its
    /// programs: none begins while it is held, and the hold, its point
    /// begun, waits for the one forming however long it takes. A point waits
    /// for its kernel however long it forms, no time cutting it; no program
    /// begins once the walks are done.
    #[test]
    fn a_hold_keeps_the_formation_between_programs() {
        let programs = Programs {
            walk: Some(FormedWalkPrograms {
                expands: vec![(Element::bf16(), Pending::new(), Pending::new())],
                decode_line: Pending::new(),
                output: Pending::new(),
                dense: Pending::new(),
                affine: Pending::new(),
                copy: Pending::new(),
            }),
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
        let quiet = programs.quiet(true).expect("a point that touches the host holds the formation");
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
        std::thread::scope(|scope| {
            let point = scope.spawn(|| programs.kernel(&programs.walk().copy).is_err());
            std::thread::sleep(pause);
            assert!(!point.is_finished(), "a point waits for its kernel forming");
            programs.walk().copy.set(Err(ExecutorCostsError::new("no kernel")));
            drop(compiling);
            assert!(point.join().unwrap(), "a kernel that failed to form never makes its point");
        });
        programs.formation.close();
        assert!(
            programs.formation.begin().is_none(),
            "no program begins once the walks are done"
        );
    }

    /// A job's scratch is what it lays out in device storage: on a machine
    /// whose upload route is host memory it is the device route's backing
    /// alone (with the move point's records), not one backing a route.
    #[test]
    fn scratch_is_the_device_stores_backings() {
        let topology = seismic::fixtures::recorded::rtx3090();
        let executor =
            topology.executors().iter().find(|executor| executor.backend() == seismic::BackendName::Cuda).unwrap();
        let (routes, _) = Route::all(&topology, executor).unwrap();
        let room = rotation_room(&routes.device);
        let (scratch, _) = ExecutorCosts::backings(&topology, executor).unwrap();
        assert!(!routes.others.is_empty(), "the 3090 has a host-backed route");
        assert!(scratch >= room && scratch < 2 * room, "scratch {scratch}, the device route's room {room}");
    }

    /// A depth is priced on the segment of the ladder it lies in, and one
    /// outside it on the nearest: a ladder whose time per token falls with
    /// depth prices each segment at its own rate, where one line through
    /// its first two rungs would price the deepest slow.
    #[test]
    fn a_depth_is_priced_on_its_ladder_segment() {
        let per_token = token_bytes(KvCodec::Dense).unwrap() as f64;
        let cost = |value| MeasuredCost {
            value,
            interval: None,
            samples: 8,
        };
        // 10 µs a call; history at 100 GB/s to 16K tokens, 200 GB/s beyond.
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
            vec![cost(at(first as f64)), cost(at(second as f64)), cost(at(third as f64))],
        )
        .unwrap();
        let price = |depth: f64| {
            let line = history.ladder().line(depth, 1e9);
            line.fixed_seconds + depth * per_token * line.seconds_per_byte
        };
        for depth in [4096., 12000., 16384., 24576., 65536.] {
            assert!((price(depth) / at(depth) - 1.).abs() < 1e-9, "{depth}");
        }
        assert!((history.ladder().line(65536., 1e9).seconds_per_byte * 200e9 - 1.).abs() < 1e-9);
    }

    /// A rung that reads faster than one below it is priced at the slower
    /// one's time, as a call over more history takes no less: its segment is
    /// flat, each byte priced at none, and the segment past it rises from
    /// the slower time.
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
        let flat = history.ladder().line(12000., 1e9);
        assert_eq!(flat.seconds_per_byte, 0.);
        assert_eq!(flat.fixed_seconds, 2e-3);
        let rising = history.ladder().line(24576., 1e9);
        let between = (HISTORY_DEPTHS[2] - HISTORY_DEPTHS[1]) as f64 * per_token;
        assert!((rising.seconds_per_byte * between / 2e-3 - 1.).abs() < 1e-12);
    }

    /// A ladder with one rung prices every depth on the line through it
    /// from no fixed cost, and one with none at the rate memory streams its
    /// bytes at.
    #[test]
    fn a_ladder_with_fewer_than_two_rungs_is_priced_through_the_origin() {
        let per_token = token_bytes(KvCodec::Dense).unwrap() as f64;
        let one = HistoryCosts::new(
            KvCodec::Dense,
            vec![MeasuredCost {
                value: 2e-3,
                interval: None,
                samples: 8,
            }],
        )
        .unwrap();
        let line = one.ladder().line(65536., 1e9);
        assert_eq!(line.fixed_seconds, 0.);
        assert!((line.seconds_per_byte * HISTORY_DEPTHS[0] as f64 * per_token / 2e-3 - 1.).abs() < 1e-12);
        let none = HistoryCosts::new(KvCodec::Dense, Vec::new()).unwrap();
        assert_eq!(
            none.ladder().line(65536., 1e9),
            pricing::HistoryLine {
                fixed_seconds: 0.,
                seconds_per_byte: 1e-9,
            }
        );
    }

    /// The plan reads everything after the probe, which it leaves out, in
    /// its order, each step one point: a job's share follows from the plan
    /// alone.
    #[test]
    fn the_plan_reads_every_step_after_the_probe_in_order() {
        let route = |storage| Route {
            route: crate::assessment::fixtures::kind(0),
            storage,
            along: Vec::new(),
            capacity: 0,
        };
        let (device, upload) = (route(Storage::Device), route(Storage::Upload));
        let (bf16, f32) = (Element::bf16(), Element::f32());
        let steps = plan(&[&device, &upload], &[bf16, f32]);
        let first = |layout| {
            [Rung::Pilot, Rung::Depth(0), Rung::Depth(1)].map(|rung| Step::Rung(layout, rung))
        };
        let deeper = |layout| (2..HISTORY_DEPTHS.len()).map(move |index| Step::Rung(layout, Rung::Depth(index)));
        let mut expected = vec![Step::Launch(GraphTiming::Device)];
        expected.extend(first(KvCodec::Dense));
        expected.extend([Step::Chain, Step::Matrix(bf16), Step::DecodeLine]);
        expected.extend(first(KvCodec::AffineK8V4));
        expected.extend([
            Step::Launch(GraphTiming::Waited),
            Step::Launch(GraphTiming::Queued),
            Step::WeightRate(1, bf16, Pass::Rate),
            Step::WeightRate(0, f32, Pass::Pilot),
            Step::WeightRate(0, f32, Pass::Rate),
        ]);
        expected.push(Step::Matrix(f32));
        expected.extend(deeper(KvCodec::Dense).chain(deeper(KvCodec::AffineK8V4)));
        assert_eq!(steps, expected);
    }

    /// The composition ratio is the chain's time over its layers' calls as
    /// the costs price them alone, each a launch: here the fixture's 300
    /// GB/s weights, 20 TFLOP/s, 10 µs and 200 GB/s history and 5 µs
    /// launches, the chain read at 1.25 times their price.
    #[test]
    fn the_composition_ratio_is_the_chain_over_its_calls_priced() {
        let costs = crate::assessment::fixtures::costs();
        let backend = seismic::BackendName::Cpu;
        let chain = chain_element(backend).unwrap();
        let programs = ProgramSet::new(
            backend,
            false,
            Sizes::for_kind(backend, seismic::ExecutorKind::Cpu),
            measured_formats(backend),
            chain,
            1 << 34,
            &[],
        )
        .unwrap();
        let (features, _) = programs.expand(chain);
        let depth = HISTORY_DEPTHS[0] as f64;
        let launch = 5e-6;
        let call = |bytes: f64, rate: f64, flops: f64| (bytes / rate).max(flops / 20e12) + launch;
        let output = chain.canonical_byte_len(&[HIDDEN, features]).unwrap() as f64;
        let history = depth * token_bytes(KvCodec::Dense).unwrap() as f64;
        let flops = (features * HIDDEN) as f64;
        let layer = call(expand_weight_bytes(chain, features).unwrap() as f64, 300e9, 4. * flops)
            + call(history, 200e9, depth * (2 * KV_HEADS * GROUP * 2 * HEAD_WIDTH) as f64)
            + 10e-6
            + call(output, 300e9, 2. * flops)
            + launch;
        let layers = 6;
        let read = ChainRead {
            timing: Timing {
                median: 1.25 * layers as f64 * layer,
                interval: None,
                samples: 8,
            },
            layers,
        };
        let costs = ExecutorCosts { chain: read.cost(&programs).unwrap(), ..costs };
        let ratio = costs.composition().unwrap();
        assert!((ratio.value / 1.25 - 1.).abs() < 1e-12, "{}", ratio.value);
    }

    /// Records held in memory.
    #[derive(Default)]
    struct Held(std::cell::RefCell<Vec<(PointKey, Record)>>);

    impl RecordStore<PointKey> for Held {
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

    /// The stored records give the probe until it is stored, then each
    /// other required figure's point (the launch graph's device time, the
    /// composition chain, the step's two host times) until it is; then
    /// complete costs, pending while every later point is not, each other
    /// figure priced. The probe recorded unobtainable gives no costs.
    #[test]
    fn stored_costs_complete_with_the_required_figures() {
        let catalog = seismic::Devices::discover(&[]).unwrap();
        let topology = catalog.topology();
        let executor = topology
            .executors()
            .iter()
            .find(|executor| executor.backend() == seismic::BackendName::Cpu)
            .unwrap()
            .clone();
        let measured = Record::Measured(Timing {
            median: 1e-3,
            interval: None,
            samples: 8,
        });
        let stored = Held::default();
        let mut missing = Vec::new();
        let (costs, records, pending) = loop {
            match ExecutorCosts::stored(&topology, &executor, &stored).unwrap() {
                StoredCosts::Missing(key) => {
                    assert!(missing.len() < 5, "a required point is missing again: {key:?}");
                    stored.store(&key, &measured).unwrap();
                    missing.push(key);
                }
                StoredCosts::Complete { costs, records, pending } => break (costs, records, pending),
            }
        };
        // The probe, the launch graph's device time, the chain and the
        // step's two host times.
        assert_eq!(missing.len(), 5, "{missing:?}");
        let probe = missing[0].clone();
        assert!(pending, "the later points are still to be measured");
        assert_eq!(records.len(), 5);
        assert!(costs.first.formats.is_empty());
        assert!(costs.composition().unwrap().value > 0.);
        let derived = costs.derived(seismic::BackendName::Cpu);
        for figure in [
            Derived::ActivationMatrix,
            Derived::DecodeLine,
            Derived::History(KvCodec::Dense),
            Derived::History(KvCodec::AffineK8V4),
        ] {
            assert!(derived.contains(&figure), "{figure:?}");
        }

        let unobtainable = Held::default();
        let reason = Reason::new("no kernel");
        unobtainable
            .store(&probe, &Record::Unobtainable { reason })
            .unwrap();
        assert!(ExecutorCosts::stored(&topology, &executor, &unobtainable).is_err());
    }

    /// Every codec a native attention entry reads is a measured layout.
    #[test]
    fn every_stored_history_layout_is_measured() {
        for name in ["dense", "affine-k8v4", "rotated-k4v4"] {
            let codec: KvCodec = name.parse().unwrap();
            let read = codec.spec(DType::BF16, 64, 64).encoding() != HistoryEncoding::Unsupported;
            assert_eq!(HISTORY_LAYOUTS.contains(&codec), read, "{name}");
        }
    }

    /// A CPU's projections are sized to its arithmetic, Vulkan integrated GPUs
    /// to bounded desktop-safe matrix dimensions, and discrete GPUs / Apple
    /// Metal to full GPU sizes.
    #[test]
    fn a_cpus_projections_are_sized_to_its_arithmetic() {
        for backend in seismic::BackendName::ALL {
            for kind in [
                seismic::ExecutorKind::Cpu,
                seismic::ExecutorKind::IntegratedGpu,
                seismic::ExecutorKind::DiscreteGpu,
            ] {
                let sizes = Sizes::for_kind(backend, kind);
                if backend == seismic::BackendName::Cpu {
                    assert_eq!(sizes.features, HIDDEN);
                    assert_eq!(
                        sizes.matrix_rows,
                        magnitude_kernels::constants::VERIFY_ROWS
                    );
                } else if backend == seismic::BackendName::Vulkan
                    && kind == seismic::ExecutorKind::IntegratedGpu
                {
                    assert_eq!(
                        (sizes.features, sizes.matrix_rows),
                        (HIDDEN, VULKAN_IGPU_MATRIX_ROWS)
                    );
                } else {
                    assert_eq!((sizes.features, sizes.matrix_rows), (16384, 512));
                }
            }
        }
    }

    /// Every program of the walk gives each static its entry declares on
    /// every backend, so no figure goes unmeasured for want of one.
    #[test]
    fn every_walk_program_gives_its_statics_on_every_backend() {
        for backend in seismic::BackendName::ALL {
            let kinds: &[seismic::ExecutorKind] = if backend == seismic::BackendName::Vulkan {
                &[
                    seismic::ExecutorKind::DiscreteGpu,
                    seismic::ExecutorKind::IntegratedGpu,
                ]
            } else {
                &[seismic::ExecutorKind::DiscreteGpu]
            };
            for &kind in kinds {
                let programs = ProgramSet::new(
                    backend,
                    false,
                    Sizes::for_kind(backend, kind),
                    measured_formats(backend),
                    chain_element(backend).unwrap(),
                    1 << 34,
                    &[],
                )
                .unwrap();
                let walk = programs.walk();
                let mut statics = vec![
                    walk.output.formation.statics(backend),
                    walk.dense.formation.statics(backend),
                    walk.affine.formation.statics(backend),
                    walk.copy.formation.statics(backend),
                ];
                statics.extend(walk.expands.iter().map(|(_, _, expand)| expand.formation.statics(backend)));
                for given in statics {
                    given.unwrap_or_else(|error| panic!("{backend:?} ({kind:?}): {}", error.message));
                }
            }
        }
    }

    /// The identity a walk's program keys its points by is the one its
    /// formation derives on the set's backend, on every backend: the set
    /// derives it once, and no key or record changes.
    #[test]
    fn a_walk_program_keys_by_the_identity_its_formation_derives() {
        fn same<E: Entry>(program: &Program<E>, backend: seismic::BackendName, tensor_ops: bool) {
            assert_eq!(program.identity(), program.formation.identity(backend, tensor_ops), "{backend:?}: {}", E::NAME);
        }
        for backend in seismic::BackendName::ALL {
            let chain = chain_element(backend).unwrap();
            let programs = ProgramSet::new(
                backend,
                false,
                Sizes::for_kind(backend, seismic::ExecutorKind::DiscreteGpu),
                measured_formats(backend),
                chain,
                1 << 34,
                &[],
            )
            .unwrap();
            let walk = programs.walk();
            same(&walk.output, backend, false);
            same(&walk.dense, backend, false);
            same(&walk.affine, backend, false);
            same(&walk.copy, backend, false);
            for (_, _, expand) in &walk.expands {
                same(expand, backend, false);
            }
        }
    }

    /// A rotation spans four times the cache in at least two sets: a call
    /// never reads the bytes the call before it read.
    #[test]
    fn a_rotation_takes_at_least_two_sets() {
        assert_eq!(rotation_sets(32 << 20, 134 << 20), 2);
        assert_eq!(rotation_sets(32 << 20, 64 << 20), 2);
        assert_eq!(rotation_sets(32 << 20, 1 << 20), 128);
        assert_eq!(rotation_sets(UNREPORTED_CACHE, 75 << 20), 14);
    }

    /// The measured formats hold the activation dtype's and the chain's,
    /// and every element a weight can be resident as, each once.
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

    /// Every backend's `dense_expand` contract admits recipes 1 (`nvfp4g16a4`),
    /// 2 (`nvfp4g16a4f`), and 3 (`mxfp8g32a8`), so `measured_formats(backend)`
    /// includes all three on CPU, Metal, CUDA, and Vulkan.
    #[test]
    fn measured_formats_excludes_elements_refuted_by_backend_dense_expand() {
        let vulkan = measured_formats(seismic::BackendName::Vulkan);
        let a4f_rows16 = Element::named("nvfp4g16a4f@rows16").unwrap();
        let a8_rows16 = Element::named("mxfp8g32a8@rows16").unwrap();
        assert!(vulkan.contains(&a4f_rows16), "Vulkan dense_expand admits nvfp4g16a4f@rows16 (operands == 2)");
        assert!(vulkan.contains(&a8_rows16), "Vulkan dense_expand admits mxfp8g32a8@rows16 (operands == 3)");
        assert!(
            vulkan.contains(&Element::named("nvfp4g16a4@rows16").unwrap()),
            "Vulkan dense_expand admits nvfp4g16a4@rows16 (operands == 1)"
        );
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
        use magnitude_kernels::{
            attention_output, attention_project, dense_expand, dense_output, dense_up,
            routed_down, routed_experts_up, routed_up,
        };
        use seismic::{BackendName, NativeSpecialization};

        let bf16 = Element::bf16();
        let f32_el = Element::f32();
        let floor = seismic::device::BackendFloor(BackendName::Vulkan);

        for weight_name in ["nvfp4g16a4f@rows16", "mxfp8g32a8@rows16"] {
            let w = Element::named(weight_name).unwrap();
            let s = u64::from(weight_name.starts_with("nvfp4"));
            let check = |name: &str,
                         imp: std::sync::Arc<seismic::NativeImplementation>,
                         statics: &[(&str, u64)]| {
                let on_dev = imp.at_device(&floor);
                let spec = statics
                    .iter()
                    .fold(NativeSpecialization::new(), |sp, (k, v)| sp.with_static(*k, *v));
                on_dev.admits(&spec).unwrap_or_else(|err| {
                    panic!("Vulkan {name} rejected {weight_name}: {err}");
                });
            };
            check(
                "dense_expand",
                seismic::generated::native_implementation_at::<dense_expand::Entry>(
                    BackendName::Vulkan,
                    &[("A", bf16), ("NW", f32_el), ("GW", w), ("UW", w)],
                )
                .unwrap()
                .unwrap(),
                &[("H", 2048), ("PT", 1), ("NM", 2048), ("F", 4096), ("GS", s), ("US", s), ("LB", 0)],
            );
            check(
                "dense_up",
                seismic::generated::native_implementation_at::<dense_up::Entry>(
                    BackendName::Vulkan,
                    &[("A", bf16), ("NW", f32_el), ("UW", w)],
                )
                .unwrap()
                .unwrap(),
                &[("H", 2048), ("F", 4096), ("US", s)],
            );
            check(
                "dense_output",
                seismic::generated::native_implementation_at::<dense_output::Entry>(
                    BackendName::Vulkan,
                    &[("A", bf16), ("DW", w)],
                )
                .unwrap()
                .unwrap(),
                &[("H", 2048), ("SN", 1), ("IN", 0), ("F", 4096), ("DS", s)],
            );
            check(
                "attention_project",
                seismic::generated::native_implementation_at::<attention_project::Entry>(
                    BackendName::Vulkan,
                    &[("A", bf16), ("Y", bf16), ("IY", bf16), ("NW", f32_el), ("QW", w), ("GW", w), ("KW", w), ("VW", w), ("IQW", w), ("IKW", w)],
                )
                .unwrap()
                .unwrap(),
                &[("D", 2048), ("PT", 1), ("NM", 2048), ("Q", 2048), ("GR", 0), ("K", 512), ("V", 512), ("IQ", 0), ("IK", 0), ("QS", s), ("GS", 0), ("KS", s), ("VS", s), ("RHT", 0)],
            );
            check(
                "attention_output",
                seismic::generated::native_implementation_at::<attention_output::Entry>(
                    BackendName::Vulkan,
                    &[("A", bf16), ("OW", w)],
                )
                .unwrap()
                .unwrap(),
                &[("D", 2048), ("SN", 1), ("IN", 0), ("Q", 16), ("W", 128), ("OS", s), ("RHT", 0)],
            );
            check(
                "routed_up",
                seismic::generated::native_implementation_at::<routed_up::Entry>(
                    BackendName::Vulkan,
                    &[("A", bf16), ("EUW", w)],
                )
                .unwrap()
                .unwrap(),
                &[("H", 2048), ("K", 8), ("F", 512), ("US", s), ("UR", s)],
            );
            check(
                "routed_down",
                seismic::generated::native_implementation_at::<routed_down::Entry>(
                    BackendName::Vulkan,
                    &[("A", bf16), ("R", f32_el), ("EDW", w)],
                )
                .unwrap()
                .unwrap(),
                &[("H", 2048), ("K", 8), ("F", 512), ("DS", s), ("DR", s)],
            );
            check(
                "routed_experts_up",
                seismic::generated::native_implementation_at::<routed_experts_up::Entry>(
                    BackendName::Vulkan,
                    &[("A", bf16), ("EUW", w), ("EDW", w)],
                )
                .unwrap()
                .unwrap(),
                &[("H", 2048), ("F", 512), ("US", s), ("UR", s), ("DS", s), ("DR", s), ("RHT", 1)],
            );
        }
    }

    /// Valid 4-row, 8-row, and 16-row timings fit the exact decode line when
    /// linear, capture the `gemv -> gemv16` jump at 16 rows even when `t8 <= t4`,
    /// collapse to a flat least-squares line (`row = 0`) when flat across all
    /// three, and collapse to zero intercept when `fixed < 0` within noise or
    /// across the `gemv -> gemv16` regime boundary.
    #[test]
    fn decode_line_fits_exact_fixed_and_row_from_four_eight_and_sixteen_rows() {
        let timing = |median, interval| Timing { median, interval, samples: 16 };
        let flops = 2.0 * (16384 * HIDDEN) as f64;
        let expected = DecodeLine::new(0.25e-12, 0.31e-12);
        let t4 = flops * (expected.fixed + 4.0 * expected.row);
        let t8 = flops * (expected.fixed + 8.0 * expected.row);
        let t16 = flops * (expected.fixed + 16.0 * expected.row);
        let fitted = fit_decode_line(&timing(t4, None), &timing(t8, None), &timing(t16, None), flops).unwrap();
        assert!((fitted.fixed - expected.fixed).abs() < 1e-24, "{fitted:?}");
        assert!((fitted.row - expected.row).abs() < 1e-24, "{fitted:?}");

        // Equal medians (zero slope, positive intercept) are valid.
        let flat = fit_decode_line(&timing(1e-3, None), &timing(1e-3, None), &timing(1e-3, None), flops).unwrap();
        assert_eq!(flat.row, 0.0);
        assert!((flat.fixed - 1e-3 / flops).abs() < 1e-24, "{flat:?}");

        // Flat across all three row counts collapses to row = 0, fixed = mean / flops.
        let tile_flat = fit_decode_line(
            &timing(95.744e-6, Some((94.208e-6, 97.792e-6))),
            &timing(88.064e-6, Some((87.381e-6, 90.453e-6))),
            &timing(90.0e-6, Some((88.5e-6, 91.5e-6))),
            flops,
        )
        .unwrap();
        assert_eq!(tile_flat.row, 0.0);
        assert!(
            (tile_flat.fixed - (95.744e-6 + 88.064e-6 + 90.0e-6) / (3.0 * flops)).abs() < 1e-24,
            "{tile_flat:?}"
        );

        // CUDA `gemv` -> `gemv16` transition: 4 and 8 rows stay flat inside one
        // 8-row tile, while 16 rows jumps to `gemv16`, yielding positive `row`.
        let gemv16 = fit_decode_line(
            &timing(95.744e-6, Some((94.208e-6, 97.792e-6))),
            &timing(88.064e-6, Some((87.381e-6, 90.453e-6))),
            &timing(160.0e-6, Some((158.0e-6, 162.0e-6))),
            flops,
        )
        .unwrap();
        assert!(gemv16.row > 0.0 && gemv16.fixed > 0.0, "{gemv16:?}");
        let pred16 = flops * (gemv16.fixed + 16.0 * gemv16.row);
        assert!((pred16 - 160.0e-6).abs() < 10.0e-6, "pred16={pred16:.3e}");

        // Steep `gemv16` occupancy drop (`t8 <= 2*t4`, `t16 = 3.25 * t4`): KKT
        // zero-intercept fit succeeds rather than failing as unobtainable.
        let steep16 = fit_decode_line(
            &timing(80e-6, None),
            &timing(80e-6, None),
            &timing(260e-6, None),
            flops,
        )
        .unwrap();
        assert_eq!(steep16.fixed, 0.0);
        assert!(steep16.row > 0.0);

        // fixed < 0 within measurement noise (2 * hi4 >= lo8): KKT zero-intercept fit.
        let zero_intercept = fit_decode_line(
            &timing(1.00e-3, Some((0.98e-3, 1.03e-3))),
            &timing(2.02e-3, Some((1.99e-3, 2.05e-3))),
            &timing(4.04e-3, Some((3.98e-3, 4.10e-3))),
            flops,
        )
        .unwrap();
        assert_eq!(zero_intercept.fixed, 0.0);
        let expected_row = (4.0 * 1.00e-3 + 8.0 * 2.02e-3 + 16.0 * 4.04e-3) / (336.0 * flops);
        assert!((zero_intercept.row - expected_row).abs() < 1e-24, "{zero_intercept:?}");

        // t8 > 2 * t4 within measurement noise (2 * hi4 >= lo8) where t16 pulls
        // the 3-point OLS intercept positive: succeeds with OLS (fixed > 0, row > 0).
        let noisy_positive = fit_decode_line(
            &timing(1.00e-3, Some((0.98e-3, 1.03e-3))),
            &timing(2.02e-3, Some((1.99e-3, 2.05e-3))),
            &timing(3.50e-3, Some((3.45e-3, 3.55e-3))),
            flops,
        )
        .unwrap();
        assert!(noisy_positive.fixed > 0.0 && noisy_positive.row > 0.0, "{noisy_positive:?}");
    }

    /// Super-linear negative-intercept beyond measurement noise (`2 * hi4 < lo8`)
    /// and non-finite or non-positive inputs return an error.
    #[test]
    fn decode_line_rejects_negative_intercept_and_non_finite() {
        let timing = |median, interval| Timing { median, interval, samples: 16 };
        let flops = 1e9;
        // t8 > 2 * t4 beyond measurement noise (2 * hi4 < lo8)
        let negative_intercept = fit_decode_line(
            &timing(1.0e-3, Some((0.98e-3, 1.02e-3))),
            &timing(2.5e-3, Some((2.45e-3, 2.55e-3))),
            &timing(5.0e-3, Some((4.95e-3, 5.05e-3))),
            flops,
        )
        .unwrap_err();
        assert!(negative_intercept.message.contains("beyond measurement noise"), "{negative_intercept}");
        // t8 > 2 * t4 beyond measurement noise (2 * hi4 < lo8), even when t16
        // pulls the 3-point OLS intercept positive (e.g. RX 9070 XT RADV scalar
        // gemv8 spill: 175 us -> 402 us -> 621 us has OLS fixed > 0).
        let radv_spill = fit_decode_line(
            &timing(175.0e-6, Some((173.0e-6, 177.0e-6))),
            &timing(402.0e-6, Some((399.0e-6, 405.0e-6))),
            &timing(621.0e-6, Some((618.0e-6, 624.0e-6))),
            flops,
        )
        .unwrap_err();
        assert!(radv_spill.message.contains("beyond measurement noise"), "{radv_spill}");
        let radv_spill_no_ci = fit_decode_line(
            &timing(175.0e-6, None),
            &timing(402.0e-6, None),
            &timing(621.0e-6, None),
            flops,
        )
        .unwrap_err();
        assert!(radv_spill_no_ci.message.contains("no confidence interval"), "{radv_spill_no_ci}");

        // t8 > 2 * t4 with missing interval states there is no noise bound
        let missing_bound = fit_decode_line(&timing(1.0e-3, None), &timing(2.02e-3, None), &timing(4.04e-3, None), flops).unwrap_err();
        assert!(missing_bound.message.contains("no confidence interval"), "{missing_bound}");
        // Non-finite, non-positive, or inverted-interval inputs
        assert!(fit_decode_line(&timing(f64::NAN, None), &timing(2.0e-3, None), &timing(4.0e-3, None), flops).is_err());
        assert!(fit_decode_line(&timing(1.0e-3, None), &timing(f64::INFINITY, None), &timing(4.0e-3, None), flops).is_err());
        assert!(fit_decode_line(&timing(1.0e-3, None), &timing(2.0e-3, None), &timing(f64::NAN, None), flops).is_err());
        assert!(fit_decode_line(&timing(0.0, None), &timing(2.0e-3, None), &timing(4.0e-3, None), flops).is_err());
        assert!(fit_decode_line(&timing(-1.0e-3, None), &timing(2.0e-3, None), &timing(4.0e-3, None), flops).is_err());
        assert!(fit_decode_line(&timing(1.0e-3, Some((f64::NAN, 1.1e-3))), &timing(2.0e-3, None), &timing(4.0e-3, None), flops).is_err());
        assert!(fit_decode_line(&timing(1.0e-3, Some((1.2e-3, 0.9e-3))), &timing(2.0e-3, None), &timing(4.0e-3, None), flops).is_err());
        assert!(fit_decode_line(&timing(1.0e-3, None), &timing(2.0e-3, None), &timing(4.0e-3, None), 0.0).is_err());
    }

    /// `ExecutorCosts::rates()` sets `DecodeLine::reference_flops` directly to
    /// the chain format's `matrix_flops(chain)` rather than clamping to `bf16`
    /// (on GPUs where quantized `q4k` matrix FLOP/s exceeds `bf16`).
    #[test]
    fn rates_decode_line_uses_chain_matrix_flops_as_reference() {
        let measured = |value| MeasuredCost { value, interval: None, samples: 8 };
        let mut gpu = crate::assessment::fixtures::costs();
        let chain = chain_element(gpu.first.route.backend).unwrap();
        gpu.activation_matrix = Some(MatrixCosts { flops: measured(19.9e12), features: 16384 });
        gpu.matrices = vec![(chain, MatrixCosts { flops: measured(26.13e12), features: 16384 })];
        gpu.decode_line = Some(DecodeLine::new(0.25e-12, 0.05e-12));
        let rates = gpu.rates(&[format_of(chain)], &[]);
        let decode = rates.decode.expect("decode line preserved");
        assert_eq!(decode.reference_flops, Some(26.13e12));
    }

    /// Unmeasured quantized formats inherit measured quantized throughput
    /// (`Q4_K` scaled by bytes-per-weight for `route_rate`, and `Q4_K`'s matrix
    /// throughput for `matrix_flops`) instead of falling back to raw `BF16`,
    /// while `plan()` measures `Q4_K` during `CostWalk::Required` and prioritizes
    /// popular catalog formats ahead of legacy formats in `CostWalk::Whole`.
    #[test]
    fn unmeasured_quantized_formats_use_quantized_fallback_and_plan_prioritizes_popular_formats() {
        let measured = |value| MeasuredCost { value, interval: None, samples: 8 };
        let rate = |bytes_per_second| WeightRate {
            bytes_per_second: measured(bytes_per_second),
            features: 16384,
        };
        let mut gpu = crate::assessment::fixtures::costs();
        let q4k = chain_element(seismic::BackendName::Cuda).unwrap();
        let eq3 = resident_element(
            Encoding::Elastic3,
            ScaledActivations::Rounded,
            HIDDEN,
            DType::BF16,
            resident_layout(ExecutionPath::Native, seismic::BackendName::Cuda),
        )
        .unwrap();
        gpu.first.activation = rate(850e9);
        gpu.activation_matrix = Some(MatrixCosts { flops: measured(80e12), features: 16384 });
        gpu.first.formats = vec![(
            q4k,
            FormatRates {
                pilot: rate(550e9),
                streamed: Some(rate(550e9)),
            },
        )];
        gpu.matrices = vec![(q4k, MatrixCosts { flops: measured(45e12), features: 16384 })];

        // Unmeasured EQ3 must NOT fall back to 850 GB/s BF16 or 80 TFLOP/s BF16!
        let eq3_rate = gpu.route_rate(gpu.first.route, eq3);
        let bpw_ratio = expand_weight_bytes(eq3, HIDDEN).unwrap() as f64
            / expand_weight_bytes(q4k, HIDDEN).unwrap() as f64;
        assert!(
            (eq3_rate - 550e9 * bpw_ratio).abs() < 1e3,
            "expected quantized bpw-scaled fallback ({:.1} GB/s), got {:.1} GB/s",
            550.0 * bpw_ratio,
            eq3_rate / 1e9,
        );
        assert!(eq3_rate < 450e9, "EQ3 fallback must be well below 850 GB/s BF16");
        assert_eq!(gpu.matrix_flops(eq3), 45e12, "EQ3 matrix_flops must fall back to Q4K, not BF16 80 TFLOP/s");
        // Dense F32 still falls back to BF16 activation rate/matrix.
        assert_eq!(gpu.route_rate(gpu.first.route, Element::f32()), 850e9);
        assert_eq!(gpu.matrix_flops(Element::f32()), 80e12);

        // `plan()` puts Q4K Pilot/Rate/Matrix inside `CostWalk::Required` and
        // orders EQ3 ahead of F32 in `CostWalk::Whole`.
        let device = Route {
            route: crate::assessment::fixtures::kind(0),
            storage: Storage::Device,
            along: Vec::new(),
            capacity: 0,
        };
        let steps = plan(&[&device], &[Element::bf16(), Element::f32(), eq3, q4k]);
        let req_end = CostWalk::Required.through(&steps);
        assert!(steps[..req_end].contains(&Step::WeightRate(0, q4k, Pass::Pilot)));
        assert!(steps[..req_end].contains(&Step::WeightRate(0, q4k, Pass::Rate)));
        assert!(steps[..req_end].contains(&Step::Matrix(q4k)));
        let eq3_pos = steps.iter().position(|s| *s == Step::WeightRate(0, eq3, Pass::Pilot)).unwrap();
        let f32_pos = steps.iter().position(|s| *s == Step::WeightRate(0, Element::f32(), Pass::Pilot)).unwrap();
        assert!(eq3_pos < f32_pos, "EQ3 pilot must precede F32 in CostWalk::Whole");
    }

    /// On a GPU whose multi-row `activation_matrix` throughput is 30×–100×
    /// higher than its memory-bound 1-row bf16 probe, measuring a format's
    /// 1-row pilot before its matrix throughput scales by
    /// `activation_matrix / one_row_flops(bf16)` (capped at `activation_matrix`)
    /// rather than degrading to 1-row FLOPs; on a CPU (`ratio ≈ 1`) one-row
    /// scaling is preserved.
    #[test]
    fn matrix_flops_scales_unmeasured_formats_by_activation_matrix_ratio() {
        let measured = |value| MeasuredCost { value, interval: None, samples: 8 };
        let rate = |bytes_per_second| WeightRate {
            bytes_per_second: measured(bytes_per_second),
            features: 16384,
        };
        let mut gpu = crate::assessment::fixtures::costs();
        // GPU: 300 GB/s 1-row bf16 (300 GFLOP/s), 30 TFLOP/s bf16 matrix (100× ratio).
        gpu.first.activation = rate(300e9);
        gpu.activation_matrix = Some(MatrixCosts { flops: measured(30e12), features: 16384 });
        gpu.matrices.clear();
        let f32_el = Element::f32();
        let q4k_el = chain_element(seismic::BackendName::Cuda).unwrap();
        gpu.first.formats = vec![
            // F32 at 300 GB/s has half bf16's 1-row FLOPs (150 GFLOP/s) -> scales 100× to 15 TFLOP/s.
            (f32_el, FormatRates { pilot: rate(300e9), streamed: None }),
            // Q4_K at 300 GB/s has >3× bf16's 1-row FLOPs -> caps at 30 TFLOP/s (never exceeds bf16).
            (q4k_el, FormatRates { pilot: rate(300e9), streamed: None }),
        ];
        assert!((gpu.matrix_flops(f32_el) - 15e12).abs() < 1e6, "got {}", gpu.matrix_flops(f32_el));
        assert!((gpu.matrix_flops(q4k_el) - 30e12).abs() < 1e6, "got {}", gpu.matrix_flops(q4k_el));
        // Once Q4_K's own matrix throughput is measured, that value is returned directly.
        gpu.matrices.push((q4k_el, MatrixCosts { flops: measured(28e12), features: 16384 }));
        assert_eq!(gpu.matrix_flops(q4k_el), 28e12);

        // CPU: 1-row bf16 is compute-bound at 100 GFLOP/s and matrix is also 100 GFLOP/s (ratio = 1).
        let mut cpu = gpu.clone();
        cpu.matrices.clear();
        cpu.first.activation = rate(100e9);
        cpu.activation_matrix = Some(MatrixCosts { flops: measured(100e9), features: 16384 });
        // F32 pilot at 100 GB/s = 50 GFLOP/s; with ratio = 1 it stays 50 GFLOP/s.
        cpu.first.formats = vec![(f32_el, FormatRates { pilot: rate(100e9), streamed: None })];
        assert!((cpu.matrix_flops(f32_el) - 50e9).abs() < 1e3, "got {}", cpu.matrix_flops(f32_el));
    }

    /// Dropping a `Compiling` guard on worker unwind releases `compiling` and
    /// wakes waiting holds, and resuming an abandoned panic inside `hold`
    /// releases `held` via its `Quiet` guard.
    #[test]
    fn compiling_and_quiet_guards_release_on_unwind() {
        let compiles = Arc::new(Compiles::default());
        let pause = std::time::Duration::from_millis(20);

        // A worker panicking while holding `Compiling` must not leak `compiling`
        // or deadlock a concurrent `hold()`.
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

        // `Quiet` is constructed before `hold()` waits on `compiling > 0`, so
        // resuming an abandoned panic releases `held` on unwind.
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
        assert_eq!(compiles.state().held, 0, "Quiet guard released held on unwind");
        drop(active);
        assert_eq!(compiles.state().compiling, 0);
    }

    /// Host step timings below the median device time (from cross-run jitter
    /// or pipelined overlap) clamp to `0.0` for both median and interval bounds.
    #[test]
    fn step_beyond_clamps_negative_values_and_intervals_at_zero() {
        let device = 100e-6;
        let below = MeasuredCost::beyond(
            Timing { median: 90e-6, interval: Some((85e-6, 95e-6)), samples: 16 },
            device,
        );
        assert_eq!(below.value, 0.0);
        assert_eq!(below.interval, Some((0.0, 0.0)));
        assert_eq!(below.samples, 16);

        let straddling = MeasuredCost::beyond(
            Timing { median: 110e-6, interval: Some((95e-6, 125e-6)), samples: 8 },
            device,
        );
        assert!((straddling.value - 10e-6).abs() < 1e-18);
        let (low, high) = straddling.interval.unwrap();
        assert_eq!(low, 0.0);
        assert!((high - 25e-6).abs() < 1e-18);

        let above = MeasuredCost::beyond(
            Timing { median: 140e-6, interval: Some((120e-6, 160e-6)), samples: 12 },
            device,
        );
        assert!((above.value - 40e-6).abs() < 1e-18);
        let (low, high) = above.interval.unwrap();
        assert!((low - 20e-6).abs() < 1e-18);
        assert!((high - 60e-6).abs() < 1e-18);
    }

    /// Regression test for BUG-033B: `ExecutorCosts::stored` holds a
    /// `seismic::PlanningSession` for the duration of its walk so every point
    /// reuses one decoded kernel bundle instead of re-hashing and
    /// deserializing the bundle on every point, then releases the pin on exit.
    #[test]
    fn stored_costs_reuses_pinned_bundle_during_walk() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Mutex;

        struct ObservingStore {
            checked: AtomicBool,
            weak_module: Mutex<Option<std::sync::Weak<seismic::generated::Module>>>,
        }

        impl RecordStore<PointKey> for ObservingStore {
            fn load(&self, _key: &PointKey) -> Result<Option<Record>, seismic::measure::StoreError> {
                if !self.checked.swap(true, Ordering::SeqCst) {
                    // Decode and drop `m1`, then fetch `m2`: only an active
                    // `PlanningSession` keeps the `Weak` cache alive across
                    // calls so `m2` reuses the exact same `Arc<Module>`.
                    let m1 = <dense_expand::Entry as Entry>::module().unwrap();
                    let ptr1 = Arc::as_ptr(&m1);
                    let weak = Arc::downgrade(&m1);
                    drop(m1);
                    let m2 = <dense_expand::Entry as Entry>::module().unwrap();
                    assert_eq!(
                        Arc::as_ptr(&m2),
                        ptr1,
                        "walk must hold an active PlanningSession so bundle modules stay pinned"
                    );
                    *self.weak_module.lock().unwrap() = Some(weak);
                }
                Ok(None)
            }

            fn store(&self, _key: &PointKey, _record: &Record) -> Result<(), seismic::measure::StoreError> {
                Ok(())
            }
        }

        let catalog = seismic::Devices::discover(&[]).unwrap();
        let topology = catalog.topology();
        let executor = topology
            .executors()
            .iter()
            .find(|executor| executor.backend() == seismic::BackendName::Cpu)
            .unwrap()
            .clone();
        let store = ObservingStore {
            checked: AtomicBool::new(false),
            weak_module: Mutex::new(None),
        };
        let _ = ExecutorCosts::stored(&topology, &executor, &store).unwrap();
        assert!(store.checked.load(Ordering::SeqCst));
        let weak = store.weak_module.lock().unwrap().take().unwrap();
        // `seismic::PlanningSession` shares a process-wide refcounted wave across
        // concurrent tests in the same binary; wait briefly for any overlapping
        // sibling test's planning wave to finish before asserting release (a real
        // leak in `ExecutorCosts::stored` keeps the wave pinned indefinitely).
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while weak.upgrade().is_some() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(
            weak.upgrade().is_none(),
            "ExecutorCosts::stored must release its PlanningSession pin on return"
        );
    }

    /// Holding `Compiles` during the probe lets the probe's kernel form
    /// uncontended while keeping background `rest` compiles paused until the
    /// probe finishes and drops its `Quiet` hold, then immediately runs them.
    #[test]
    fn probe_formation_completes_uncontended_before_background_compiles_start() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let compiles = Arc::new(Compiles::default());
        let probe_ready = Pending::<&'static str>::new();
        let background_started = Arc::new(AtomicUsize::new(0));

        // Probe acquires the hold immediately (as `Measured::time` does when `share.probe`).
        let probe_hold = compiles.hold();

        let thread = {
            let compiles = Arc::clone(&compiles);
            let probe_ready = Arc::clone(&probe_ready);
            let background_started = Arc::clone(&background_started);
            std::thread::spawn(move || {
                // Probe kernel forms outside `Compiles::begin()`, so it is never blocked by `probe_hold`.
                if !compiles.is_closed() {
                    probe_ready.set("probe-formed");
                }
                // Background kernels gate on `Compiles::begin()` and pause until `probe_hold` drops.
                for _ in 0..4 {
                    let Some(_compiling) = compiles.begin() else {
                        return;
                    };
                    background_started.fetch_add(1, Ordering::SeqCst);
                }
            })
        };

        assert_eq!(*probe_ready.wait(), "probe-formed");
        // Give the formation thread a brief window to reach `compiles.begin()`;
        // no background compile may start while the probe holds `probe_hold`.
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert_eq!(
            background_started.load(Ordering::SeqCst),
            0,
            "background compiles must not run while the probe holds formation"
        );

        // Once the probe drops its hold, all background compiles run to completion.
        drop(probe_hold);
        thread.join().unwrap();
        assert_eq!(background_started.load(Ordering::SeqCst), 4);
    }

    /// Issue #507: Vulkan `IntegratedGpu` executors (e.g., Intel UHD/Arc iGPU, AMD APU)
    /// must use bounded matrix probe sizes well under desktop preemption/TDR limits
    /// instead of the 137-GFLOP `(16384, 512)` discrete-GPU dispatch, while discrete GPUs
    /// and Apple Metal `IntegratedGpu` retain `(16384, 512)`.
    #[test]
    fn vulkan_integrated_gpu_uses_bounded_matrix_probe_sizes() {
        let igpu_topology = seismic::fixtures::recorded::arrow_lake_linux();
        let igpu = igpu_topology
            .executors()
            .iter()
            .find(|e| {
                e.backend() == seismic::BackendName::Vulkan
                    && e.kind() == seismic::ExecutorKind::IntegratedGpu
            })
            .expect("arrow_lake_linux fixture has a Vulkan IntegratedGpu");
        let igpu_programs = ProgramSet::with_walk(igpu, &[]).unwrap();
        let igpu_sizes = igpu_programs.walk().sizes;
        let igpu_flops = 4.0 * (igpu_sizes.matrix_rows * igpu_sizes.features * HIDDEN) as f64;
        assert!(
            igpu_sizes.features <= HIDDEN
                && igpu_sizes.matrix_rows > magnitude_kernels::constants::VERIFY_ROWS
                && igpu_sizes.matrix_rows <= 128
                && igpu_flops < 10e9,
            "Vulkan IntegratedGpu matrix probe must be bounded (<=4096 features, 9..=128 rows, <10 GFLOPs), got {igpu_sizes:?} ({:.2} GFLOPs)",
            igpu_flops / 1e9,
        );

        let discrete_topology = seismic::fixtures::recorded::rtx3090();
        let discrete = discrete_topology
            .executors()
            .iter()
            .find(|e| {
                e.backend() == seismic::BackendName::Vulkan
                    && e.kind() == seismic::ExecutorKind::DiscreteGpu
            })
            .expect("rtx3090 fixture has a Vulkan DiscreteGpu");
        let discrete_programs = ProgramSet::with_walk(discrete, &[]).unwrap();
        assert_eq!(
            (discrete_programs.walk().sizes.features, discrete_programs.walk().sizes.matrix_rows),
            (16384, 512),
            "Vulkan DiscreteGpu keeps full matrix probe sizes",
        );

        let metal_topology = seismic::fixtures::recorded::m4_pro();
        let metal = metal_topology
            .executors()
            .iter()
            .find(|e| e.backend() == seismic::BackendName::Metal)
            .expect("m4_pro fixture has a Metal executor");
        let metal_programs = ProgramSet::with_walk(metal, &[]).unwrap();
        assert_eq!(
            (metal_programs.walk().sizes.features, metal_programs.walk().sizes.matrix_rows),
            (16384, 512),
            "Apple Metal IntegratedGpu keeps full matrix probe sizes",
        );

        // Retraced (`ExecutorCosts::stored`) and Measured (`ProgramSet::with_walk`) derive
        // identical bounded `features` for the Vulkan IntegratedGpu probe point.
        let empty = Held::default();
        let StoredCosts::Missing(probe_key) = ExecutorCosts::stored(&igpu_topology, igpu, &empty).unwrap() else {
            panic!("empty store must request the probe point");
        };
        assert_eq!(
            probe_key.point.get("features").copied(),
            Some(igpu_sizes.features),
            "Retraced and Measured must agree on bounded iGPU features"
        );
    }

    /// Issue #507: injecting `ExecutionError::DeviceLost` on a point must abort `walk()`
    /// immediately so subsequent points are never attempted on the dead logical device.
    #[test]
    fn device_lost_aborts_walk_immediately_without_attempting_later_points() {
        struct DeviceLostTimes {
            calls: usize,
        }

        impl Times for DeviceLostTimes {
            type Missing = std::convert::Infallible;
            const MEASURES: bool = true;

            fn time(
                &mut self,
                _spec: PointSpec,
                _programs: &ProgramSet,
                _build: &mut Build<'_>,
                _share: Share,
            ) -> Result<Timing, Stop<Self::Missing>> {
                self.calls += 1;
                if self.calls == 1 {
                    // Probe succeeds so the walk enters the multi-step loop.
                    return Ok(Timing {
                        median: 1e-3,
                        interval: None,
                        samples: 3,
                    });
                }
                // First step after probe hits ExecutionError::DeviceLost.
                let outcome: Outcome<CallError, ExecutorCostsError> = Outcome::Failed(
                    CallError::Execution(seismic::ExecutionError::DeviceLost(
                        "vkGetQueryPoolResults: The logical device has been lost".into(),
                    )),
                );
                timed(&outcome)
            }

            fn time_apart(
                &mut self,
                spec: PointSpec,
                programs: &ProgramSet,
                build: &mut Build<'_>,
                share: Share,
            ) -> Result<Timing, Stop<Self::Missing>> {
                self.time(spec, programs, build, share)
            }

            fn done_with(&mut self, _route: NativeKind) {}
        }

        let catalog = seismic::Devices::discover(&[]).unwrap();
        let topology = catalog.topology();
        let executor = topology
            .executors()
            .iter()
            .find(|e| e.backend() == seismic::BackendName::Cpu)
            .unwrap()
            .clone();
        let mut mock = DeviceLostTimes { calls: 0 };
        let result = walk(&topology, &executor, &mut mock, CostWalk::Whole);
        assert!(
            result.is_err(),
            "walk must abort immediately on ExecutionError::DeviceLost"
        );
        assert_eq!(
            mock.calls, 2,
            "walk must not attempt any point after DeviceLost (attempted {} calls instead of 2)",
            mock.calls
        );
    }

    /// Issue #539: on a Windows 11 Ryzen 5 7530U integrated Radeon with a
    /// 256 MiB BIOS `DEVICE_LOCAL` carve-out (`heap[0]`), 7.45 GiB shared heap
    /// (`heap[1]`), and 256 MiB BAR window (`heap[2]`), `Route::all` must pick
    /// the 7.45 GiB shared kind (id 1) for `Storage::Device` instead of
    /// confining measurements to the 256 MiB carve-out (id 0), and
    /// `rotation_room` must sum the additive `host_class_paths` grants capped
    /// by the route's heap rather than taking `.min()` (which collapsed room to
    /// 32 MiB and skipped all dense history rungs).
    ///
    /// Contrast: on large-carve-out APUs (`radeon_780m_windows` 12 GiB DL,
    /// `strix_halo_windows` 73 GiB DL), `Route::all` preserves the large
    /// `DEVICE_LOCAL` kind first; on `lunar_lake_windows` (128 MiB DXGI
    /// dedicated + 19.3 GiB unified heap), `rotation_room` sees the full
    /// 19.3 GiB unified heap instead of 128 MiB / 8 = 16 MiB.
    #[test]
    fn ryzen_7530u_routes_device_measurements_to_shared_heap_and_preserves_large_carveout_igpus() {
        let ryzen = seismic::fixtures::recorded::ryzen_7530u_windows();
        let ryzen_gpu = seismic::PhysicalIdentity::Uuid(seismic::fixtures::uuid(
            seismic::fixtures::RYZEN_7530U_WINDOWS_UUID,
        ));
        let ryzen_vk = seismic::fixtures::executor(&ryzen, seismic::BackendName::Vulkan, &ryzen_gpu);
        let (routes, placements) = Route::all(&ryzen, ryzen_vk).unwrap();
        // Kind 0 is the 256 MiB DL carve-out; kind 1 is the 7.45 GiB HV|HC heap;
        // kind 2 is the 7.45 GiB HV|HC|C heap.
        assert_eq!(
            routes.device.route.id, 1,
            "256 MiB carve-out iGPU must measure Storage::Device on the 7.45 GiB shared heap, not the 256 MiB carve-out"
        );
        assert_eq!(placements.device.first.id, 1);
        assert_eq!(placements.upload.first.id, 1);
        assert_eq!(placements.host.first.id, 2);
        assert_eq!(routes.device.capacity, seismic::fixtures::RYZEN_7530U_WINDOWS_HEAPS[1]);
        assert_eq!(
            rotation_room(&routes.device),
            seismic::fixtures::RYZEN_7530U_WINDOWS_HEAPS[1] / ROTATION_SHARE
        );
        // 8K dense KV history (64 MiB) must comfortably fit in `rotation_room` (~953 MiB).
        let dense_8k = HISTORY_DEPTHS[0] * token_bytes(KvCodec::Dense).unwrap();
        assert!(
            dense_8k <= rotation_room(&routes.device),
            "8K dense history ({dense_8k} B) must fit in Ryzen 5 7530U rotation_room ({} B)",
            rotation_room(&routes.device)
        );
        // Upload shares kind 1 with Device, so only Host (kind 2) remains in `others`.
        assert_eq!(routes.others.len(), 1);
        assert_eq!(routes.others[0].route.id, 2);

        // Large-carve-out Radeon 780M (12.6 GiB DL > 6.3 GiB shared) keeps DL kind 0.
        let r780 = seismic::fixtures::recorded::radeon_780m_windows();
        let r780_gpu = seismic::PhysicalIdentity::Uuid(seismic::fixtures::uuid(
            seismic::fixtures::RADEON_780M_WINDOWS_UUID,
        ));
        let r780_vk = seismic::fixtures::executor(&r780, seismic::BackendName::Vulkan, &r780_gpu);
        let (r780_routes, _) = Route::all(&r780, r780_vk).unwrap();
        assert_eq!(r780_routes.device.route.id, 0);
        assert_eq!(r780_routes.device.capacity, seismic::fixtures::RADEON_780M_WINDOWS_HEAPS[0]);

        // Windows Lunar Lake (128 MiB DXGI dedicated + 16 GB WDDM shared cap,
        // below raw 19.28 GB heap) must see the DXGI-bounded unified capacity,
        // not 128 MiB and not the over-reported raw Vulkan heap.
        let lnl = seismic::fixtures::recorded::lunar_lake_windows();
        let lnl_gpu = seismic::PhysicalIdentity::Uuid(seismic::fixtures::uuid(
            seismic::fixtures::LUNAR_LAKE_UUID,
        ));
        let lnl_vk = seismic::fixtures::executor(&lnl, seismic::BackendName::Vulkan, &lnl_gpu);
        let (lnl_routes, _) = Route::all(&lnl, lnl_vk).unwrap();
        let expected_lnl_cap = seismic::fixtures::LUNAR_LAKE_WINDOWS_DEDICATED
            + seismic::fixtures::LUNAR_LAKE_WINDOWS_HOST / 2;
        assert_eq!(lnl_routes.device.capacity, expected_lnl_cap);
        assert_eq!(
            rotation_room(&lnl_routes.device),
            expected_lnl_cap / ROTATION_SHARE
        );
    }

    /// Issue #539: `weight_sets` bounds rotated weight sets by
    /// `route_capacity / WEIGHT_ROTATION_SHARE` on small-memory routes while
    /// keeping full `CACHE_MULTIPLE * UNREPORTED_CACHE` (1 GiB) on >= 4.5 GiB
    /// routes, and `next_backing_size` packs rotations into exact `<= 256 MiB`
    /// chunks with zero alignment/tail slop.
    #[test]
    fn weight_sets_and_backing_chunks_bound_allocations_cleanly() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let bf16_igpu_set = expand_weight_bytes(Element::bf16(), HIDDEN).unwrap();
        assert_eq!(bf16_igpu_set, 64 * MIB);

        // >= 4.5 GiB routes (including Ryzen 5 7530U's 7.45 GiB shared heap) keep full 16 sets.
        assert_eq!(weight_sets(UNREPORTED_CACHE, 8_000_634_880, bf16_igpu_set, true), 16);
        assert_eq!(weight_sets(UNREPORTED_CACHE, 24 * GIB, 256 * MIB, true), 4);
        assert_eq!(weight_sets(UNREPORTED_CACHE, 5 * GIB, 75 * MIB, true), 14);
        // Small single-heap routes clamp to route_capacity / 4 (at least 1 set).
        assert_eq!(weight_sets(UNREPORTED_CACHE, 2 * GIB, bf16_igpu_set, true), 8);
        assert_eq!(weight_sets(UNREPORTED_CACHE, 512 * MIB, bf16_igpu_set, true), 2);
        assert_eq!(weight_sets(UNREPORTED_CACHE, 256 * MIB, bf16_igpu_set, true), 1);
        assert_eq!(weight_sets(UNREPORTED_CACHE, 256 * MIB, bf16_igpu_set, false), 1);

        // 16 sets * 2 weights of 32 MiB (bf16, alignment=2) pack into exact 256 MiB chunks,
        // never a single 1,073,741,856-byte (1 GiB + 32) allocation.
        let tensors = vec![(32 * MIB, 2u64); 32];
        let mut chunks = Vec::new();
        let mut pos = 0;
        while pos < tensors.len() {
            let size = next_backing_size(&tensors[pos..], BACKING_CHUNK_BYTES);
            chunks.push(size);
            let mut end = 0u64;
            while pos < tensors.len() {
                let (bytes, align) = tensors[pos];
                let start = end.next_multiple_of(align);
                if start + bytes <= size {
                    end = start + bytes;
                    pos += 1;
                } else {
                    break;
                }
            }
        }
        assert_eq!(chunks, vec![256 * MIB; 4]);

        // Non-divisor tensor sizes (e.g. two 150 MiB tensors) allocate exact 150 MiB chunks,
        // with zero wasted 106 MiB tail.
        let uneven = vec![(150 * MIB, 16u64); 2];
        assert_eq!(next_backing_size(&uneven, BACKING_CHUNK_BYTES), 150 * MIB);
        // Oversized single operand (> 256 MiB) raises chunk cap to fit cleanly.
        let large = vec![(512 * MIB, 16u64)];
        assert_eq!(next_backing_size(&large, BACKING_CHUNK_BYTES.max(512 * MIB)), 512 * MIB);
    }

    #[test]
    fn backings_matches_program_set_sizing_and_kernel_count() {
        let topology = seismic::fixtures::recorded::arrow_lake_linux();
        let executor = topology
            .executors()
            .iter()
            .find(|e| e.backend() == seismic::BackendName::Vulkan)
            .expect("arrow_lake_linux fixture has a Vulkan executor");
        let (backings, kernels) = ExecutorCosts::backings(&topology, executor).unwrap();
        let backend = executor.backend();
        let chain = chain_element(backend).unwrap();
        let converts = match topology.shared_ranges_lie_in_device_memory(executor) {
            true => ConvertForm::reference(backend).unwrap().into_iter().collect::<Vec<_>>(),
            false => Vec::new(),
        };
        let programs = ProgramSet::new(
            backend,
            executor.forms_tensor_operations(),
            Sizes::of(executor),
            measured_formats(backend),
            chain,
            executor.limits().max_allocation.bytes(),
            &converts,
        )
        .unwrap();
        assert_eq!(kernels, programs.kernels());
        assert!(backings > 0);
    }
}
