//! What one kernel call costs on a device, from what it reads and computes
//! and the device's measured rates: the per-call formula every launch price
//! is built from.
//!
//! A call costs the slower of its bytes and its arithmetic, plus its
//! attention's fixed cost ([`CallSeconds`]):
//!
//! - bytes: weights (a routed call's distinct experts its rows read, as its
//!   caller states them, [`ExpertRead`]; of independent rows
//!   E · (1 − (1 − k/E)^N) slabs, [`expert_union`]), each format's at its own
//!   weight rate; other depth-independent bytes (rows, sequences' state,
//!   uploaded rows) at the activation format's rate; history (each
//!   sequence's read at its depth) along its layout's line
//!   ([`HistoryFigure`]), or at the activation rate where no attention entry
//!   reads it;
//! - arithmetic: the rows' matmul FLOPs over their format's throughput, in
//!   a small-row form no faster than its row line ([`RowSlopeLine`]), and
//!   attention's over the activation format's;
//! - physical launches are priced once per selected step, after composition.
//!
//! A launch of several calls ([`compose`]) costs its calls, each its
//! multiplicity of times, and the selected dispatches. The measured composition
//! ratio scales those costs before adding the
//! host's step cost under its lookahead policy and each submission boundary
//! its calls end beyond its own at the round trip ([`LaunchSeconds`]).
//!
//! Formats and history layouts are keyed by their stable names
//! ([`Format`], [`Layout`]); what a rate is and how it was measured is the
//! caller's.

use std::fmt;

mod history;
pub use history::{HistoryRead, HistoryTraversal, ObservedHistory, RecurrentScanVisits};

/// A weight format, by its element's unique storage name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Format(pub &'static str);

/// A history layout, by its codec's identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Layout(pub &'static str);

/// The storage kinds operands are allocated in: a graph run's inputs lie in
/// upload storage; host storage holds shared words and an expert bank's host
/// tier, which a streamed layer's device reads in place.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Storage {
    Device,
    Upload,
    Host,
}

impl Storage {
    /// Every kind, in declaration order.
    pub const ALL: [Self; 3] = [Self::Device, Self::Upload, Self::Host];
}

/// Matmul FLOPs over weights resident in one format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Flops {
    pub format: Format,
    pub flops: u64,
}

/// Weight bytes resident in one format, which its own weight rate prices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bytes {
    pub format: Format,
    pub bytes: u64,
}

/// The routed slabs a call reads: `selected` of `experts` equal
/// slabs per row, the union of the rows' choices once per call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoutedSlabs {
    pub experts: u64,
    pub selected: u64,
    /// One expert's bytes over every expert tensor the call reads, by
    /// format.
    pub slab_bytes: Vec<Bytes>,
    /// One expert's FLOPs per row over those tensors, by format.
    pub slab_flops: Vec<Flops>,
}

/// What one call reads and computes. Weights and per-sequence state are in
/// device storage; the host writes upload rows.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Work {
    /// Weights read whole, once per call, by format.
    pub weights: Vec<Bytes>,
    pub experts: Option<RoutedSlabs>,
    /// Device bytes each row reads and writes.
    pub row_bytes: u64,
    /// Upload bytes each row reads.
    pub upload_row_bytes: u64,
    /// Each row's matmul FLOPs, by weight format.
    pub row_flops: Vec<Flops>,
    /// Device state each sequence reads and writes, whatever its depth.
    pub sequence_bytes: u64,
    pub history: Option<HistoryRead>,
}

impl Work {
    /// The formats the call reads or computes in, whole weights' and
    /// experts' alike, repeated where several of its amounts are of one: the
    /// formats whose rates its price reads ([`Rates::covers`]).
    pub fn formats(&self) -> impl Iterator<Item = Format> + '_ {
        let experts = self.experts.iter().flat_map(|experts| {
            experts.slab_bytes.iter().map(|bytes| bytes.format).chain(experts.slab_flops.iter().map(|flops| flops.format))
        });
        self.weights.iter().map(|bytes| bytes.format).chain(self.row_flops.iter().map(|flops| flops.format)).chain(experts)
    }

    /// The history layout the call reads, if it reads one of a layout.
    pub fn layout(&self) -> Option<Layout> {
        self.history.and_then(|history| history.layout)
    }
}

/// Missing service inputs, including unmeasured rates and unresolved demand.
/// The same set accompanies a launch and the union of its DAG's demands.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct MissingServiceRates(u32);

impl MissingServiceRates {
    pub const VECTOR: Self = Self(1);
    pub const MATRIX_FP: Self = Self(1 << 1);
    pub const MATRIX_S8: Self = Self(1 << 2);
    pub const DRAM: Self = Self(1 << 3);
    pub const L2: Self = Self(1 << 4);
    pub const SMEM: Self = Self(1 << 5);
    pub const LSU: Self = Self(1 << 6);
    pub const BARRIER: Self = Self(1 << 7);
    pub const LAUNCH: Self = Self(1 << 8);
    pub const LINK: Self = Self(1 << 9);
    pub const SMT: Self = Self(1 << 10);
    pub const WORKGROUP_TRAFFIC: Self = Self(1 << 11);
    pub const CACHE_REUSE: Self = Self(1 << 12);
    pub const BARRIER_COUNT: Self = Self(1 << 13);
    pub const LOCAL_TRAFFIC: Self = Self(1 << 14);
    /// Unresolved resource evidence. The estimated register demand cannot
    /// support the requested residency. Only a loaded function can settle it.
    pub const REGISTER_RESIDENCY: Self = Self(1 << 15);
    pub const LOAD_SECTORS: Self = Self(1 << 16);
    pub const SUBGROUP_BARRIER: Self = Self(1 << 17);
    pub const CONTROL: Self = Self(1 << 18);
    pub const REMOTE_RELEASE: Self = Self(1 << 19);
    pub const ELAPSED: Self = Self(1 << 20);
    pub const SYMBOLIC_DOMAIN: Self = Self(1 << 21);
    pub const TRANSFER: Self = Self(1 << 22);
    pub const UNSUPPORTED: Self = Self(1 << 23);
    pub const SCALAR: Self = Self(1 << 24);
    /// The movement's executed instruction multiset is unproved.
    pub const MOVEMENT_BODY: Self = Self(1 << 25);
    /// The movement's stream footprint or access multiplicity is unproved.
    pub const MOVEMENT_ACCESS: Self = Self(1 << 26);
    pub const DEMAND_OVERFLOW: Self = Self(1 << 27);
    /// A proved resource ceiling for guarded rows, without an observed
    /// population. The ceiling alone is never a nominal price.
    pub const GUARDED_WORK: Self = Self(1 << 28);
    pub const SUBGROUP_BARRIER_COUNT: Self = Self(1 << 29);
    pub const MATRIX_IDENTITY: Self = Self(1 << 30);

    pub fn has_work_envelope(self) -> bool {
        self.contains(Self::CACHE_REUSE) || self.contains(Self::GUARDED_WORK)
    }

    /// A simultaneous cache-placement and branch uncertainty retains
    /// both obligations until priced on their common physical domain.
    pub fn only_work_envelope(self) -> bool {
        let allowed = Self::CACHE_REUSE.0
            | Self::GUARDED_WORK.0
            | Self::BARRIER_COUNT.0
            | Self::SUBGROUP_BARRIER_COUNT.0;
        self.0 != 0 && (self.0 & !allowed) == 0
    }

    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub fn contains(self, services: Self) -> bool {
        self.0 & services.0 == services.0
    }

    pub fn names(self) -> impl Iterator<Item = &'static str> {
        [
            (Self::VECTOR, "vec_fp32_tflops"),
            (Self::MATRIX_FP, "matrix_fp_tflops"),
            (Self::MATRIX_S8, "matrix_s8_tops"),
            (Self::DRAM, "dram_bw_gb_s"),
            (Self::L2, "l2_bw_gb_s"),
            (Self::SMEM, "smem_bw_gb_s"),
            (Self::LSU, "lsu_bw_gb_s"),
            (Self::BARRIER, "barrier_latency_ns"),
            (Self::LAUNCH, "launch_overhead_us"),
            (Self::LINK, "collective_transport"),
            (Self::SMT, "cpu_sibling_interference"),
            (Self::WORKGROUP_TRAFFIC, "workgroup_access_bytes"),
            (Self::CACHE_REUSE, "repeated_read_hit_rate"),
            (Self::BARRIER_COUNT, "dynamic_barriers_per_cta"),
            (Self::LOCAL_TRAFFIC, "local_memory_access_bytes"),
            (Self::REGISTER_RESIDENCY, "unresolved_register_residency"),
            (Self::LOAD_SECTORS, "global_load_sector_service"),
            (Self::SUBGROUP_BARRIER, "subgroup_barrier_latency_ns"),
            (Self::CONTROL, "control_wait"),
            (Self::REMOTE_RELEASE, "remote_release"),
            (Self::ELAPSED, "elapsed_time"),
            (Self::SYMBOLIC_DOMAIN, "symbolic_domain"),
            (Self::TRANSFER, "transfer"),
            (Self::UNSUPPORTED, "unsupported_service"),
            (Self::SCALAR, "scalar_instruction"),
            (Self::MOVEMENT_BODY, "movement_body_proof"),
            (Self::MOVEMENT_ACCESS, "movement_access_proof"),
            (Self::DEMAND_OVERFLOW, "demand_overflow"),
            (Self::GUARDED_WORK, "guarded_population"),
            (Self::SUBGROUP_BARRIER_COUNT, "dynamic_subgroup_barriers_per_cta"),
            (Self::MATRIX_IDENTITY, "matrix_instruction_or_mode"),
        ].into_iter().filter_map(move |(flag, name)| (self.0 & flag.0 != 0).then_some(name))
    }
}

impl std::fmt::Debug for MissingServiceRates {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_set().entries(self.names()).finish()
    }
}

impl std::ops::BitOrAssign for MissingServiceRates {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

/// Why a call or a launch has no price.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PriceError {
    /// The measured route does not cover this representation.
    WeightRate { storage: Storage, format: Format },
    /// This representation has no measured matrix throughput.
    MatrixRate(Format),
    /// No small-row arithmetic measurement for multi-row decode.
    DecodeLine,
    /// A decode step of rows outside the decode row classes, beyond which
    /// prefill forms run.
    DecodeRows { rows: u64, decode_rows: u64 },
    /// A row class or independently priced subgraph has no dispatch quote.
    Launches(String),
    /// Even a legal nonempty graph could not be priced. No graph was
    /// selected, so provider coverage and legality remain uninspected.
    Uninspected { missing: MissingServiceRates },
    /// A legal selected graph has demands the device profile cannot price.
    MissingRates(MissingServiceRates),
    /// History no attention entry reads: why.
    History(String),
    /// The composition ratio: why it has no figure.
    Composition(String),
}

impl fmt::Display for PriceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WeightRate { storage, format } => write!(formatter, "missing {storage:?} transfer rate for {format:?}"),
            Self::DecodeLine => formatter.write_str("missing multi-row decode throughput"),
            Self::MatrixRate(format) => write!(formatter, "missing matrix throughput for {format:?}"),
            Self::DecodeRows { rows, decode_rows } => write!(
                formatter,
                "a decode step of {rows} rows is not one the decode demand describes (1 to {decode_rows} rows; beyond, prefill forms run)"
            ),
            Self::Uninspected { missing } => write!(formatter,
                "missing mandatory service {missing:?}, provider coverage and legality not inspected"),
            Self::MissingRates(rates) => write!(formatter, "missing device service rates {rates:?}"),
            Self::Launches(reason) | Self::History(reason) | Self::Composition(reason) => formatter.write_str(reason),
        }
    }
}

impl std::error::Error for PriceError {}

/// The cost of a history call at one depth: the segment of a layout's
/// ladder the depth lies in (the nearest where it lies outside), as a fixed
/// cost per call and the seconds each history byte read beyond it takes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HistoryLine {
    pub fixed_seconds: f64,
    pub seconds_per_byte: f64,
}

/// A depth-indexed piecewise-linear cost ladder: one unit's bytes, and each
/// rung read, its depth in units and one call's seconds there, each at least
/// that of every rung below it, as a call over greater depth takes no less time.
#[derive(Clone, Debug, PartialEq)]
pub struct DepthLadder {
    per_token: u64,
    rungs: Vec<(f64, f64)>,
}

impl DepthLadder {
    /// The ladder of `per_token` bytes a token whose rungs read `rungs`,
    /// `(depth, seconds)` strictly ascending in positive depth.
    pub fn new(per_token: u64, rungs: impl IntoIterator<Item = (u64, f64)>) -> Option<Self> {
        assert!(
            per_token > 0,
            "invariant violated: history ladder per_token must be positive"
        );
        let mut prev_depth = 0u64;
        let rungs: Vec<_> = rungs
            .into_iter()
            .scan(0f64, |slowest, (depth, seconds)| {
                assert!(
                    depth > prev_depth,
                    "invariant violated: history ladder depths must be positive and strictly ascending ({depth} after {prev_depth})"
                );
                prev_depth = depth;
                *slowest = slowest.max(seconds);
                Some((depth as f64, *slowest))
            })
            .collect();
        // Separating the fixed call time from the marginal byte time needs two depths.
        (rungs.len() >= 2).then_some(Self { per_token, rungs })
    }

    /// The line of the segment `tokens` lies in. Its seconds per byte are
    /// the far rung's time beyond the near one's, none on a flat segment;
    /// its fixed cost the near time less its bytes' time, none where the
    /// line meets zero tokens below zero seconds.
    pub fn line(&self, tokens: f64) -> HistoryLine {
        let per_token = self.per_token as f64;
        let segment = self.rungs.windows(2).position(|pair| tokens <= pair[1].0).unwrap_or(self.rungs.len() - 2);
        let [(near_depth, near), (far_depth, far)] = [self.rungs[segment], self.rungs[segment + 1]];
        let seconds_per_byte = (far - near) / ((far_depth - near_depth) * per_token);
        HistoryLine { fixed_seconds: (near - near_depth * per_token * seconds_per_byte).max(0.), seconds_per_byte }
    }
}

/// A history layout's figure: its ladder, measured along device storage's
/// first route, its seconds a byte scaled up by
/// `slowdown`, the slowest route of the placement against that one, since
/// a kernel reads no faster than the path its history lies along.
#[derive(Clone, Debug, PartialEq)]
pub struct HistoryFigure {
    pub ladder: DepthLadder,
    pub slowdown: f64,
}

impl HistoryFigure {
    /// A call's line over `tokens` of the layout's history.
    pub fn line(&self, tokens: f64) -> HistoryLine {
        assert!(
            self.slowdown.is_finite() && self.slowdown > 0.0,
            "invariant violated: history figure slowdown must be finite and positive, got {}",
            self.slowdown
        );
        let line = self.ladder.line(tokens);
        HistoryLine { seconds_per_byte: line.seconds_per_byte / self.slowdown, ..line }
    }
}

/// The device's rates a call is priced at: each format's weight bytes a
/// second in each storage, each format's matrix FLOPs a second, the format
/// activations take (`activation`), each history layout's figure (or why
/// none reads it), a launch's seconds, and a decode form's row line where
/// it was measured (`decode`).
#[derive(Clone, Debug, PartialEq)]
pub struct Rates {
    pub activation: Format,
    pub weights: Vec<(Storage, Format, f64)>,
    pub flops: Vec<(Format, f64)>,
    pub history: Vec<(Layout, Result<HistoryFigure, PriceError>)>,
    pub launch: f64,
    pub decode: Option<RowSlopeLine>,
}

/// What a small-row form's rows cost in arithmetic, whatever the weights'
/// format: a small-row GEMV issues each row's activation words apart, so its
/// arithmetic grows by a fixed time a FLOP per row from its intercept
/// (`fixed + row · rows` seconds a FLOP of one row), not at the matrix units'
/// throughput. Measured on a projection's slope over small row counts; none
/// where it was not, leaving multi-row decode unpriced.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RowSlopeLine {
    pub fixed: f64,
    pub row: f64,
}

impl Rates {
    pub fn require_weight_rate(&self, storage: Storage, format: Format) -> Result<f64, PriceError> {
        self.weights.iter()
            .find(|(at, read, _)| *at == storage && *read == format)
            .map(|&(_, _, rate)| rate)
            .filter(|rate| rate.is_finite() && *rate > 0.)
            .ok_or(PriceError::WeightRate { storage, format })
    }

    pub fn require_matrix_rate(&self, format: Format) -> Result<f64, PriceError> {
        self.flops.iter()
            .find(|(read, _)| *read == format)
            .map(|&(_, rate)| rate)
            .filter(|rate| rate.is_finite() && *rate > 0.)
            .ok_or(PriceError::MatrixRate(format))
    }

    /// A forecast consumes only the operations and routes it actually uses.
    /// Selected schedules carry their own independent price.
    pub fn require_operations(&self, storage: Storage, bytes: &[Bytes], flops: &[Flops]) -> Result<(), PriceError> {
        for read in bytes {
            self.require_weight_rate(storage, read.format)?;
        }
        for operation in flops {
            self.require_matrix_rate(operation.format)?;
        }
        Ok(())
    }

    /// Arithmetic over inputs already admitted by require_operations.
    pub fn weight_rate(&self, storage: Storage, format: Format) -> f64 {
        self.require_weight_rate(storage, format).expect("admitted transfer")
    }

    pub fn matrix_flops(&self, format: Format) -> f64 {
        self.require_matrix_rate(format).expect("admitted computation")
    }

    /// The activation format's bytes a second in `storage`.
    pub fn activations(&self, storage: Storage) -> f64 {
        self.weight_rate(storage, self.activation)
    }

    /// `layout`'s history figure, or why no entry reads it.
    pub fn history(&self, layout: Layout) -> Result<&HistoryFigure, PriceError> {
        let (_, figure) = self
            .history
            .iter()
            .find(|(read, _)| *read == layout)
            .ok_or_else(|| PriceError::History(format!("no history figure of {layout:?}")))?;
        figure.as_ref().map_err(Clone::clone)
    }

    /// Whether the rates price every format of `formats` in every storage
    /// and every layout of `layouts`.
    pub fn covers(&self, formats: &[Format], layouts: &[Layout]) -> bool {
        formats.iter().chain([&self.activation]).all(|&format| {
            Storage::ALL.iter().all(|&storage| self.weights.iter().any(|(at, read, _)| *at == storage && *read == format))
                && self.flops.iter().any(|(read, _)| *read == format)
        }) && layouts.iter().all(|layout| self.history.iter().any(|(read, _)| read == layout))
    }

    /// The seconds of `bytes` read from `storage`, each format's at its
    /// weight rate there, `scale` times over.
    pub fn weights_in(&self, storage: Storage, bytes: &[Bytes], scale: f64) -> f64 {
        bytes.iter().fold(0.0, |seconds, bytes| seconds + scale * bytes.bytes as f64 / self.weight_rate(storage, bytes.format))
    }

    /// The seconds of `bytes` in device storage, `scale` times over.
    pub fn weights(&self, bytes: &[Bytes], scale: f64) -> f64 {
        self.weights_in(Storage::Device, bytes, scale)
    }

    /// The seconds of `flops` over their format's throughput, `scale` times
    /// over.
    pub fn compute(&self, flops: &[Flops], scale: f64) -> f64 {
        flops.iter().fold(0.0, |seconds, flops| seconds + scale * flops.flops as f64 / self.matrix_flops(flops.format))
    }

    /// The seconds of `rows` rows of `flops` each in a decode form: at a
    /// single row (`rows <= 1`), single-row GEMV is priced by its own format's
    /// weight rate and matrix throughput alone (never by the multi-row
    /// [`RowSlopeLine`] fitted at 4 and 8 rows); at multiple rows (`rows > 1`),
    /// no faster than the matrix throughput nor than the decode row line
    /// where it was measured.
    fn decode_compute(&self, flops: &[Flops], rows: f64) -> Result<f64, PriceError> {
        let matrix = self.compute(flops, rows);
        if rows <= 1.0 || matrix == 0.0 {
            return Ok(matrix);
        }
        self.decode.ok_or(PriceError::DecodeLine).map(|line| {
            let one = flops.iter().map(|flops| flops.flops as f64).sum::<f64>();
            matrix.max(one * (line.fixed + line.row * rows))
        })
    }

    /// The seconds of routed expert `slab_flops` in a decode form reading
    /// `experts` distinct slabs and computing `picks` row-slab picks: when
    /// each active slab runs at most one row (`picks <= experts`), single-row
    /// routed GEMV is priced by its own format's weight rate and matrix
    /// throughput alone; when slabs average more than one row
    /// (`picks > experts`), its decode-line time is
    /// `one * (experts * line.fixed + picks * line.row)`, no faster than the
    /// matrix throughput `compute(slab_flops, picks)`.
    fn decode_expert_compute(&self, slab_flops: &[Flops], experts: f64, picks: f64) -> Result<f64, PriceError> {
        let matrix = self.compute(slab_flops, picks);
        if picks <= experts || matrix == 0.0 {
            return Ok(matrix);
        }
        self.decode.ok_or(PriceError::DecodeLine).map(|line| {
            let one = slab_flops.iter().map(|flops| flops.flops as f64).sum::<f64>();
            matrix.max(one * (experts * line.fixed + picks * line.row))
        })
    }
}

/// What a launch is priced with beside its calls' rates: the composition
/// ratio its calls' sum is scaled by (or why it has none), and the host's
/// seconds a launch beyond its device time, pipelined (runs queued back to
/// back) and as one submit and wait.
#[derive(Clone, Debug, PartialEq)]
pub struct Figures {
    pub rates: Rates,
    pub composition: Result<f64, PriceError>,
    pub step_pipelined: f64,
    pub step_round_trip: f64,
}

impl Figures {
    /// The step cost a launch under `lookahead` pays.
    pub fn step_seconds(&self, lookahead: bool) -> f64 {
        match lookahead {
            true => self.step_pipelined,
            false => self.step_round_trip,
        }
    }
}

/// What a launch is priced with: the figures, and whether its decode runs
/// with lookahead (steps queued ahead) or each submitted and waited for.
#[derive(Clone, Copy, Debug)]
pub struct Pricing<'a> {
    pub figures: &'a Figures,
    pub lookahead: bool,
}

/// One call's time and its parts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CallSeconds {
    /// Its bytes' time.
    pub bytes: f64,
    /// Its arithmetic's time.
    pub compute: f64,
    /// Its attention's fixed cost per call.
    pub fixed: f64,
}

impl CallSeconds {
    /// The slower of traffic and arithmetic, plus the fixed call cost.
    pub fn total(&self) -> f64 {
        self.bytes.max(self.compute) + self.fixed
    }

    /// Whether its arithmetic, not its bytes, bounds it.
    pub fn compute_bound(&self) -> bool {
        self.compute > self.bytes
    }
}

/// The expected slabs `rows` rows read of `experts` slabs, each row
/// choosing `selected` of them: every slab not chosen by any row is not
/// read, E · (1 − (1 − k/E)^rows), the union of their `rows · k` picks
/// (`picked_union`).
pub fn expert_union(experts: u64, selected: u64, rows: u64) -> f64 {
    expert_union_for_rows(experts, selected, rows as f64)
}

/// The expected slabs `picks` picks read of `experts` slabs, picked `selected`
/// to a row: E · (1 − (1 − k/E)^(picks/k)), the union of `picks/k` rows'
/// choices, whole rows' or not.
fn picked_union(experts: u64, selected: u64, picks: u64) -> f64 {
    expert_union_for_rows(experts, selected, picks as f64 / selected as f64)
}

/// Independent uniform top-k union for an integral row count, or its
/// continuous extension when a quote supplies mean rows.
pub fn expert_union_for_rows(experts: u64, selected: u64, rows: f64) -> f64 {
    assert!(
        selected > 0 && selected <= experts,
        "invariant violated: selected experts ({selected}) must satisfy 0 < selected <= experts ({experts})"
    );
    let experts_f = experts as f64;
    assert!(rows.is_finite() && rows >= 0.);
    if rows == 0. { return 0.; }
    if rows == 1. { return selected as f64; }
    let log_miss = (-(selected as f64 / experts_f)).ln_1p();
    -experts_f * (rows * log_miss).exp_m1()
}

/// The distinct experts a routed call's rows read and the picks they
/// compute: what its caller knows of how its rows route.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpertRead {
    pub experts: f64,
    pub picks: f64,
}

impl ExpertRead {
    /// `rows` rows routing independently, each computing every pick
    /// ([`expert_union`]).
    pub fn independent(experts: &RoutedSlabs, rows: u64) -> Self {
        Self::picked(experts, rows * experts.selected)
    }

    /// `picks` picks routing independently, `selected` to a row, each
    /// computed.
    pub fn picked(experts: &RoutedSlabs, picks: u64) -> Self {
        Self { experts: picked_union(experts.experts, experts.selected, picks), picks: picks as f64 }
    }
}

/// The time of `work` at `rows` rows of `sequences` sequences and `depth`
/// tokens of context, in its batch
/// (matrix) form, with the measured figure for its history layout.
/// A routed call's rows are routing
/// independently, each computing every pick.
pub fn call_seconds(work: &Work, rates: &Rates, rows: u64, sequences: u64, depth: u32) -> Result<CallSeconds, PriceError> {
    let read = work.experts.as_ref().map(|experts| ExpertRead::independent(experts, rows));
    seconds(work, rates, rows, sequences, depth, false, read)
}

/// The time of `work` as [`call_seconds`] prices it, in a decode form
/// ([`Rates::decode_compute`] and [`Rates::decode_expert_compute`]), a routed
/// call's rows reading and computing `read` (none exactly where it routes
/// nothing).
pub fn decode_call_seconds(work: &Work, rates: &Rates, rows: u64, sequences: u64, depth: u32, read: Option<ExpertRead>) -> Result<CallSeconds, PriceError> {
    seconds(work, rates, rows, sequences, depth, true, read)
}

/// The time of `work` as [`call_seconds`] prices it, in either decode
/// (`decode == true`) or batch/matrix form, its routed experts read and
/// computed as `read` (none exactly where it routes nothing).
fn seconds(work: &Work, rates: &Rates, rows: u64, sequences: u64, depth: u32, decode: bool, read: Option<ExpertRead>) -> Result<CallSeconds, PriceError> {
    rates.require_operations(Storage::Device, &work.weights, &work.row_flops)?;
    if let Some(experts) = &work.experts {
        rates.require_operations(Storage::Device, &experts.slab_bytes, &experts.slab_flops)?;
    }
    let rows_f = rows as f64;
    let mut compute = if decode {
        rates.decode_compute(&work.row_flops, rows_f)?
    } else {
        rates.compute(&work.row_flops, rows_f)
    };
    let mut bytes = rates.weights(&work.weights, 1.0);
    match (&work.experts, read) {
        (Some(experts), Some(read)) => {
            bytes += rates.weights(&experts.slab_bytes, read.experts);
            compute += if decode {
                rates.decode_expert_compute(&experts.slab_flops, read.experts, read.picks)?
            } else {
                rates.compute(&experts.slab_flops, read.picks)
            };
        }
        (None, None) => {}
        _ => panic!("invariant violated: a call's experts are read exactly where it routes"),
    }
    let activations = rows_f * work.row_bytes as f64 + sequences as f64 * work.sequence_bytes as f64;
    if activations > 0.0 {
        bytes += activations / rates.require_weight_rate(Storage::Device, rates.activation)?;
    }
    let upload = rows_f * work.upload_row_bytes as f64;
    if upload > 0.0 {
        bytes += upload / rates.require_weight_rate(Storage::Upload, rates.activation)?;
    }
    let mut fixed = 0.0;
    if let Some(read) = &work.history {
        let history = read.price(rates, rows, sequences, depth)?;
        bytes += history.bytes;
        fixed = history.fixed;
        compute += history.compute;
    }
    Ok(CallSeconds { bytes, compute, fixed })
}

/// The calls of `works`' time at one row and `depth` tokens alone, each a
/// launch, in decode form: what a composition chain's calls are priced at
/// alone, matching `step_seconds`.
pub fn calls_seconds(works: &[Work], rates: &Rates, depth: u32) -> Result<f64, PriceError> {
    works.iter().try_fold(0.0, |seconds, work| {
        let read = work.experts.as_ref().map(|experts| ExpertRead::independent(experts, 1));
        Ok(seconds + decode_call_seconds(work, rates, 1, 1, depth, read)?.total() + rates.launch)
    })
}

/// A call's time in a launch and the calls of it the launch makes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CallTerm {
    pub seconds: CallSeconds,
    pub multiplicity: u64,
}

/// The cost the scheduler actually used to compare one row class. This is a
/// conditional estimate at the planner's shape and service assumptions. It
/// carries neither an observed latency nor an upper or lower bound.
#[derive(Clone, Debug, PartialEq)]
pub struct SelectedEstimate {
    pub plan_id: String,
    pub target: seismic_topology::PhysicalIdentity,
    pub precision_digest: [u8; 32],
    pub class_rows: u32,
    /// Requested visible tokens by source entry. Static extents take precedence.
    pub history_tokens: std::collections::BTreeMap<usize, ObservedHistory>,
    /// Observed per-segment step counts by recurrent scan source entry.
    /// Strictly distinct by type from attention KV depths (`history_tokens`).
    pub scan_visits: std::collections::BTreeMap<usize, RecurrentScanVisits>,
    pub launches: u64,
    pub dram_bytes: u64,
    pub l2_bytes: u64,
    /// Requested bytes priced by the measured footprint response without tier attribution.
    pub working_set_bytes: u64,
    /// At least one launch or wire used a measured endpoint outside the sampled footprint range.
    pub extrapolated_working_set: bool,
    pub critical_path_us: f64,
    pub capacity_us: f64,
    /// Included in wall time via the selected dependency graph.
    pub exchange_service_us: f64,
    pub wall_us: f64,
    /// Known gaps in the search. Empty does not certify completeness.
    pub unresolved: Vec<String>,
}

/// Exactly one source of device time per step. A forecast prices a
/// workload with no matching selected execution, including uncomposed
/// entries and distinct sequence or routing assumptions.
#[derive(Clone, Debug, PartialEq)]
pub enum DevicePrice {
    Selected(std::sync::Arc<SelectedEstimate>),
    Forecast {
        calls: Vec<CallTerm>,
        launches: u64,
        dispatch_seconds: f64,
        composition: f64,
    },
}

/// The device price already includes launch overhead. Only external host
/// bookkeeping and submission round trips remain to be paid.
#[derive(Clone, Debug, PartialEq)]
pub struct LaunchSeconds {
    pub device: DevicePrice,
    pub step: f64,
    pub boundaries: f64,
}

impl LaunchSeconds {
    pub fn new(device: DevicePrice, boundaries: u64, pricing: &Pricing<'_>) -> Self {
        Self {
            device,
            step: pricing.figures.step_seconds(pricing.lookahead),
            boundaries: boundaries as f64 * pricing.figures.step_round_trip,
        }
    }

    pub fn total(&self) -> f64 {
        let device = match &self.device {
            DevicePrice::Selected(estimate) => estimate.wall_us * 1e-6,
            DevicePrice::Forecast { calls, dispatch_seconds, composition, .. } => {
                composition * (dispatch_seconds + calls.iter().map(|call| call.multiplicity as f64 * call.seconds.total()).sum::<f64>())
            }
        };
        device + self.step + self.boundaries
    }
}

/// Forecast a workload with no matching selected estimate. Only the
/// physical dispatch count carries over from the covering class.
pub fn compose(calls: Vec<CallTerm>, launches: u64, boundaries: u64, pricing: &Pricing<'_>) -> Result<LaunchSeconds, PriceError> {
    let device = DevicePrice::Forecast {
        calls,
        launches,
        dispatch_seconds: launches as f64 * pricing.figures.rates.launch,
        composition: pricing.figures.composition.clone()?,
    };
    Ok(LaunchSeconds::new(device, boundaries, pricing))
}
