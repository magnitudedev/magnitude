//! The one cost function of where a missed expert is computed: what a
//! streamed layer's misses add to its step, given the
//! GPU's hits, from lines this machine measured. The route's assignment
//! (through the policy words the host writes between flights,
//! [`ExpertLines::policy`], which the route computes this function from:
//! streaming_words.seismic's assignment), the bank's sizing
//! and assessment's streamed estimate (both
//! [`crate::StreamedLayers::step_seconds`]), a prompt group's stages, which its
//! size, merge sets and places are formed by (the executor's `streaming`), and the
//! harness's bar all price a layer by [`ExpertLines::serve`]; nothing else
//! prices one.
//!
//! An expert of `r` rows a layer's route chose costs, by where it is
//! computed:
//! - **the CPU**, from host memory: `t_cpu(r)` ([`CpuLines`], measured by
//!   the CPU pool's own kernel), the CPU's first of a step adding the
//!   handshake;
//! - **the GPU in place**, its record read where the host tier holds it
//!   (over the link on a discrete GPU): `t_link(r)`;
//! - **the GPU after a move**, its record's bytes moved over the link by
//!   device work behind the pass's wait (a prompt group's fill from the
//!   tier, or its converts' reads of the conveyor's records), then computed
//!   from the GPU's memory: `t_copy + t_gpu(r)`, `t_copy` the link line's
//!   record (`GpuLines::link`'s weights: the same link bytes), none on
//!   unified memory, whose bank has no host tier to move from.
//!
//! Which sites a miss may take is the pass's graph's ([`Pass`]): a decode
//! step's route assigns each miss to the CPU or in place; a prompt group's
//! pass moves every cold expert and computes it resident.
//!
//! The GPU's lines are its kernels' measured costs (`ExecutorCosts`) at the
//! expert's bytes and arithmetic, each storage's own route ([`GpuLines`]).
//!
//! A layer's misses can be served only after its router, and the only GPU
//! work of the layer that does not wait on them is its hits. The decoder
//! minimizes the later of the two queue ends over whole-record assignments.
//! A tie minimizes CPU completion, CPU records and then GPU completion.
//! Only equivalent witnesses are resolved by the stable input ordering.
//! Neither a backlog nor a delayed file release is a sustained rate.
//! The layer then adds
//!
//! ```text
//! exposed = end − hits
//! ```
//!
//! to its step: nothing done after the router hides more than the hits. Its
//! parts ([`Exposed`]) are what held the end: the GPU's queue past its hits
//! (`gpu_end − hits`), and the CPU's past the GPU's (`max(0, cpu_end −
//! gpu_end)`), split into its experts' part and the handshake its queue
//! carries, the rest.
//!
//! Every line is in whole nanoseconds ([`Nanoseconds`]), each within a
//! policy word, so at whole rows the function's sums are exact integers, the
//! same the route's u64 arithmetic computes from the policy words: the host
//! states the rule, the route computes it, and a host test runs the route's
//! reference body against [`ExpertLines::serve`].

use crate::lines::{FileLine, ReadLine, RecordLine};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::num::NonZeroU64;

/// Zero-cost per-record landing line (for tests or zero-overhead landing).
pub const ZERO_RECORD_LINE: RecordLine = match RecordLine::new(0.0, 0.0) {
    Ok(line) => line,
    Err(_) => panic!("zero record line is valid"),
};

/// Zero-cost host file landing line.
pub const ZERO_FILE_LINE: FileLine = FileLine { landing: ZERO_RECORD_LINE };

/// A line's whole nanoseconds, the nearest to what was measured, at most a
/// policy word's (`i32::MAX`, 2.1 s): every line of the cost function, so
/// the route reads each as it is ([`ExpertLines::policy`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "u32", into = "u32")]
pub struct Nanoseconds(u32);

/// Why seconds make no line: not finite and non-negative, or past a policy
/// word.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineError(pub f64);

impl fmt::Display for LineError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} s makes no line of whole nanoseconds within a policy word", self.0)
    }
}

impl std::error::Error for LineError {}

impl Nanoseconds {
    /// The whole nanoseconds nearest `seconds`.
    pub fn of(seconds: f64) -> Result<Self, LineError> {
        let nanoseconds = (seconds * 1e9).round();
        match nanoseconds >= 0. && nanoseconds <= i32::MAX as f64 {
            true => Ok(Self(nanoseconds as u32)),
            false => Err(LineError(seconds)),
        }
    }

    /// The whole nanoseconds nearest `seconds`, a line's term (finite and
    /// not negative, which a fit's terms are by construction), at most a
    /// policy word's: a term past a word is priced at the most a word says,
    /// the dearest the route weighs.
    pub fn saturating(seconds: f64) -> Self {
        assert!(seconds.is_finite() && seconds >= 0., "a line's term of {seconds} s");
        Self((seconds * 1e9).round().min(i32::MAX as f64) as u32)
    }

    /// As a float, in nanoseconds: exact.
    pub fn get(self) -> f64 {
        f64::from(self.0)
    }

    /// As its policy word.
    pub fn word(self) -> i32 {
        self.0 as i32
    }
}

impl TryFrom<u32> for Nanoseconds {
    type Error = LineError;

    fn try_from(nanoseconds: u32) -> Result<Self, LineError> {
        match nanoseconds <= i32::MAX as u32 {
            true => Ok(Self(nanoseconds)),
            false => Err(LineError(f64::from(nanoseconds) * 1e-9)),
        }
    }
}

impl From<Nanoseconds> for u32 {
    fn from(nanoseconds: Nanoseconds) -> Self {
        nanoseconds.0
    }
}

/// A CPU line in rows: an expert of `r` rows takes `one + (r − 1) · row`,
/// `row` its cost's bound ([`RowCost::bound`]).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RowLine {
    pub one: Nanoseconds,
    pub row: RowCost,
}

impl RowLine {
    /// An expert's nanoseconds at `rows` rows (a mean, where it is one).
    pub fn nanoseconds(&self, rows: f64) -> f64 {
        self.one.get() + (rows - 1.) * self.row.bound().get()
    }
}

/// What a row costs the CPU, as measured: a slope above its points'
/// resolution, or one within it, which the measurement bounds by the
/// resolution and no finer. Either is priced at its bound: the slope, or
/// the most the measurement admits.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum RowCost {
    Measured(Nanoseconds),
    AtMost(Nanoseconds),
}

impl RowCost {
    /// What the cost function prices a row at.
    pub fn bound(self) -> Nanoseconds {
        match self {
            Self::Measured(row) | Self::AtMost(row) => row,
        }
    }
}

/// A measured request: the fastest of its samples, each on records no
/// sample before it read, and the resolution of that fastest, the second
/// fastest less it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sample {
    pub seconds: f64,
    pub resolution: f64,
}

impl Sample {
    /// The sample of `seconds`, a request's times; none of fewer than two,
    /// whose fastest has no resolution.
    pub fn of(seconds: &[f64]) -> Option<Self> {
        let mut sorted = seconds.to_vec();
        sorted.sort_by(f64::total_cmp);
        match sorted[..] {
            [fastest, next, ..] => Some(Self { seconds: fastest, resolution: next - fastest }),
            _ => None,
        }
    }
}

/// A GPU line: an expert of `r` rows takes the slower of reading its record
/// and its arithmetic, `max(weights, r · row)`, as the GPU's kernels stream
/// the one and compute the other at once.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PassLine {
    pub weights: Nanoseconds,
    pub row: Nanoseconds,
}

impl PassLine {
    /// An expert's nanoseconds at `rows` rows.
    pub fn nanoseconds(&self, rows: f64) -> f64 {
        self.weights.get().max(rows * self.row.get())
    }

    /// The line of an expert whose record reads in `weights` seconds and
    /// whose arithmetic takes `row` seconds a row.
    pub fn of(weights: f64, row: f64) -> Result<Self, LineError> {
        Ok(Self { weights: Nanoseconds::of(weights)?, row: Nanoseconds::of(row)? })
    }
}

/// The CPU pool's lines over a layer's records: an expert (its rows read
/// from host memory), and the handshake a request adds whatever it
/// computes: the device's request noticed and its answer published, as a
/// request of no entries takes.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CpuLines {
    pub expert: RowLine,
    pub handshake: Nanoseconds,
}

/// Why the CPU's requests make no lines.
#[derive(Clone, Debug, PartialEq)]
pub enum CpuLinesError {
    /// The pool could not answer its requests.
    Unmeasured(String),
    /// A layer's lines take an expert and two rows; it has `experts`
    /// choices and `rows` rows.
    Narrow { experts: usize, rows: usize },
    /// Its points `(experts, rows, seconds)`, beyond the handshake's
    /// seconds, give an expert no cost.
    Falling { handshake: f64, points: [(usize, usize, f64); 3] },
    /// A line past a policy word.
    Line(LineError),
}

impl fmt::Display for CpuLinesError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unmeasured(reason) => write!(formatter, "the CPU pool answered no request: {reason}"),
            Self::Narrow { experts, rows } => {
                write!(formatter, "a layer of {experts} choices and {rows} rows makes no CPU line")
            }
            Self::Falling { handshake, points } => {
                write!(formatter, "the CPU's points {points:?} beyond a handshake of {handshake} s give an expert no cost")
            }
            Self::Line(error) => write!(formatter, "a CPU line: {error}"),
        }
    }
}

impl std::error::Error for CpuLinesError {}

/// A measurement of CPU pool requests ([`CpuLines::measured`]): each
/// request's `(experts, rows)` to its [`Sample`], in order.
pub type Measure<'a> = dyn Fn(&[(usize, usize)]) -> Result<Vec<Sample>, String> + 'a;

impl CpuLines {
    /// The lines through requests the pool answered (`measure`: each
    /// request's `(experts, rows)`, each expert chosen by that many rows,
    /// its fastest seconds from its publication to its answer and their
    /// resolution, [`Sample`]). The handshake is a request of no entries,
    /// measured as itself. The lines are taken at the
    /// decode's operating point, the handshake removed: an expert's seconds
    /// are what `experts` experts of one row take beyond it, each; a row's
    /// what one expert of `rows` rows (the widest decode's, so the slope's
    /// signal is the largest the shape has) takes beyond one of one row,
    /// each, measured where it exceeds the two points' resolutions over the
    /// rows between, else at most that ([`RowCost`]). Only an expert of no
    /// cost refuses the lines.
    pub fn measured(
        experts: usize,
        rows: usize,
        measure: &Measure<'_>,
    ) -> Result<Self, CpuLinesError> {
        if experts == 0 || rows < 2 {
            return Err(CpuLinesError::Narrow { experts, rows });
        }
        let requests = [(1, 1), (experts, 1), (1, rows)];
        let samples = measure(&[(0, 0), requests[0], requests[1], requests[2]]).map_err(CpuLinesError::Unmeasured)?;
        let handshake = samples[0].seconds;
        let ns = |seconds| Nanoseconds::of(seconds).map_err(CpuLinesError::Line);
        let line = |samples: &[Sample]| {
            let expert = (samples[1].seconds - handshake) / experts as f64;
            if expert.is_nan() || expert <= 0. {
                let points = std::array::from_fn(|at| (requests[at].0, requests[at].1, samples[at].seconds));
                return Err(CpuLinesError::Falling { handshake, points });
            }
            let between = (rows - 1) as f64;
            let row = (samples[2].seconds - samples[0].seconds) / between;
            let resolution = (samples[2].resolution + samples[0].resolution) / between;
            let row = match row > resolution {
                true => RowCost::Measured(ns(row)?),
                false => RowCost::AtMost(ns(resolution)?),
            };
            Ok(RowLine { one: ns(expert)?, row })
        };
        Ok(Self { expert: line(&samples[1..])?, handshake: ns(handshake)? })
    }
}

/// The GPU's lines over a layer's expert: its record read in place where
/// the host tier holds it (over the link; on unified memory, the GPU's own
/// memory), and from the GPU's memory; the frozen load-time pure PCIe DMA
/// transfer time (`link.weights - resident.weights`); and the moves the link
/// carries beside a step's reads of the layer ([`Moves`]).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GpuLines {
    pub link: PassLine,
    pub resident: PassLine,
    pub moves: Moves,
    /// Load-time pure PCIe DMA transfer time (`link.weights - resident.weights`),
    /// frozen at construction so runtime [`ExpertLines::passed`] observations
    /// updating `link.weights` never alter the DMA baseline.
    pub baseline_dma: Nanoseconds,
}

impl GpuLines {
    /// Construct GPU lines from calibrated link and resident pass lines,
    /// freezing `baseline_dma = (link.weights - resident.weights).max(0)`.
    pub fn new(link: PassLine, resident: PassLine) -> Self {
        let dma = link.weights.0.saturating_sub(resident.weights.0);
        Self {
            link,
            resident,
            moves: Moves::NONE,
            baseline_dma: Nanoseconds(dma),
        }
    }

    /// Construct GPU lines for unified memory (no separate discrete link;
    /// `link == resident`, `baseline_dma == 0`).
    pub const fn unified(resident: PassLine) -> Self {
        Self {
            link: resident,
            resident,
            moves: Moves::NONE,
            baseline_dma: Nanoseconds(0),
        }
    }

    /// Load-time pure PCIe DMA transfer time (`baseline_dma`),
    /// immune to runtime [`ExpertLines::passed`] inflation of `link.weights`.
    pub fn dma_ns(&self) -> f64 {
        self.baseline_dma.get()
    }

    /// A single-row GPU-only selector cannot know which tier entries
    /// it will choose before launching. Each choice is distinct. The
    /// singleton pays the whole host round trip and H2D batch intercept,
    /// so a strict singleton win covers every nonempty subset. Keep the
    /// direct route on a tie or when outstanding moves share the link.
    pub fn demand_beats_direct(&self, transfer: ReadLine, bytes: u64, round_trip: f64) -> bool {
        let resident = self.resident.nanoseconds(1.);
        self.moves.link.get() == 0. && bytes != 0 && round_trip > 0.
            && transfer.seconds_per_byte() > 0. && resident > 0.
            && (round_trip + transfer.seconds(bytes)) * 1e9 + resident < self.link.nanoseconds(1.)
    }
}

/// The moves (promotions: host tier records copied into the GPU's memory)
/// beside a layer's reads, a decode step's share of a layer, as the load
/// measures them: the time they hold the link (`link`), which the layer's
/// reads in place wait behind, and the records they read from host memory
/// (`records`), which its CPU and link reads share. The copy engine moves
/// them whatever layer the step is at, so each layer bears an even share.
/// None where nothing moves: unified memory, which has no link, and a load
/// before it measured a move.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Moves {
    pub link: Nanoseconds,
    pub records: f64,
}

impl Moves {
    /// No move.
    pub const NONE: Self = Self { link: Nanoseconds(0), records: 0. };
}

/// Whether CPU offload is enabled on a discrete host tier.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum CpuOffload {
    Disabled,
    Enabled(CpuLines),
}

impl CpuOffload {
    pub const fn as_lines(&self) -> Option<&CpuLines> {
        match self {
            Self::Disabled => None,
            Self::Enabled(lines) => Some(lines),
        }
    }

    pub const fn lines(self) -> Option<CpuLines> {
        match self {
            Self::Disabled => None,
            Self::Enabled(lines) => Some(lines),
        }
    }
}

/// Why a [`DiscreteHost`] configuration violates its bus-contention invariant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostTopologyError {
    /// Concurrent `joint_memory` time cannot be faster than uncontended `memory` time.
    JointFasterThanUncontended { memory_ns: u32, joint_ns: u32 },
}

impl fmt::Display for HostTopologyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::JointFasterThanUncontended { memory_ns, joint_ns } => write!(
                f,
                "contended joint_memory ({joint_ns} ns) cannot be less than uncontended memory ({memory_ns} ns)"
            ),
        }
    }
}

impl std::error::Error for HostTopologyError {}

/// Calibrated discrete host tier: optional CPU offload, uncontended host RAM
/// read time, contended `DMA ∥ CPU` joint host RAM time (`>= memory`),
/// contended PCIe link weight-read time, and host-side file landing line.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DiscreteHost {
    pub cpu: CpuOffload,
    /// One tier record's uncontended read time (`b / B_mem`) from host memory.
    pub memory: Nanoseconds,
    /// One tier record's read time (`b / B_joint`) from shared `HostRam` under
    /// concurrent `DMA ∥ CPU` traffic (`>= memory`).
    pub joint_memory: Nanoseconds,
    /// Contended PCIe link weight-read time per expert when CPU-site runs
    /// concurrently with PCIe H2D DMA on the shared `HostRam` bus.
    pub contended_link: Nanoseconds,
    /// Host-tier file landing line (`fixed + n * record`).
    pub landing: FileLine,
}

impl DiscreteHost {
    /// Construct a discrete host tier, verifying `joint_memory >= memory`.
    pub fn new(
        cpu: CpuOffload,
        memory: Nanoseconds,
        joint_memory: Nanoseconds,
        contended_link: Nanoseconds,
        landing: FileLine,
    ) -> Result<Self, HostTopologyError> {
        if joint_memory < memory {
            return Err(HostTopologyError::JointFasterThanUncontended {
                memory_ns: memory.0,
                joint_ns: joint_memory.0,
            });
        }
        Ok(Self {
            cpu,
            memory,
            joint_memory,
            contended_link,
            landing,
        })
    }

    /// Construct a discrete host tier with uncontended bus/link rates
    /// (`joint_memory == memory`, `contended_link == link_weights`).
    pub const fn uncontended(
        cpu: CpuOffload,
        memory: Nanoseconds,
        link_weights: Nanoseconds,
        landing: FileLine,
    ) -> Self {
        Self {
            cpu,
            memory,
            joint_memory: memory,
            contended_link: link_weights,
            landing,
        }
    }
}

/// Static host-memory topology of a streamed expert layer: unified memory vs
/// discrete GPU + host RAM tier. Eliminates cross-topology optionality
/// (`memory: None` paired with `cpu: Some`, or `Unified` paired with `FileLine`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum HostTier {
    /// Unified memory (Apple Silicon, DGX Spark): no separate host RAM tier,
    /// no PCIe link contention, device landing converts records in place.
    Unified { landing: RecordLine },
    /// Discrete GPU with separate host RAM tier, PCIe link, optional CPU offload,
    /// and host-side file landing.
    Discrete(DiscreteHost),
}

/// How a prompt group stages host-tier misses into GPU memory.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TierTransfer {
    /// Unified memory: records stay in place with zero host-to-device copy.
    UnifiedInPlace,
    /// Discrete GPU without async CE H2D DMA: staged over the GPU link line.
    LinkZeroCopy,
    /// Discrete GPU with measured Copy-Engine H2D DMA line (`tier_copy_dma`).
    DiscreteDma(ReadLine),
}

impl TierTransfer {
    /// Default topology-matched transfer mode when no separate CE DMA line is attached.
    pub const fn for_host(tier: &HostTier) -> Self {
        match tier {
            HostTier::Unified { .. } => Self::UnifiedInPlace,
            HostTier::Discrete(_) => Self::LinkZeroCopy,
        }
    }

    /// Resolve a bank-level transfer policy for a specific layer's [`HostTier`]:
    /// unified layers with the default `LinkZeroCopy` bank policy resolve to
    /// `UnifiedInPlace`, while explicit mismatches (`DiscreteDma` on unified or
    /// `UnifiedInPlace` on discrete) still fail [`Self::assert_matches_tier`].
    pub const fn resolve_for_layer(self, tier: &HostTier) -> Self {
        match (tier, self) {
            (HostTier::Unified { .. }, Self::LinkZeroCopy) => Self::UnifiedInPlace,
            _ => self,
        }
    }

    /// Assert that `self` matches the layer's static [`HostTier`] topology.
    pub fn assert_matches_tier(&self, tier: &HostTier) {
        match (tier, self) {
            (HostTier::Unified { .. }, Self::UnifiedInPlace)
            | (HostTier::Discrete(_), Self::LinkZeroCopy | Self::DiscreteDma(_)) => {}
            (HostTier::Unified { .. }, Self::LinkZeroCopy | Self::DiscreteDma(_)) => {
                panic!("invariant violated: discrete link/DMA transfer ({self:?}) on unified HostTier");
            }
            (HostTier::Discrete(_), Self::UnifiedInPlace) => {
                panic!("invariant violated: UnifiedInPlace transfer on discrete HostTier");
            }
        }
    }
}

/// A streamed layer's lines on the host's side: its static host-memory topology
/// ([`HostTier`]) and non-zero expert record byte size.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HostLines {
    pub tier: HostTier,
    pub record_bytes: NonZeroU64,
}

impl HostLines {
    /// Construct host lines for unified memory.
    pub const fn unified(landing: RecordLine, record_bytes: NonZeroU64) -> Self {
        Self { tier: HostTier::Unified { landing }, record_bytes }
    }

    /// Construct host lines for a discrete GPU host tier.
    pub const fn discrete(discrete: DiscreteHost, record_bytes: NonZeroU64) -> Self {
        Self { tier: HostTier::Discrete(discrete), record_bytes }
    }

    /// Non-zero expert record size in bytes.
    pub const fn record_bytes(&self) -> u64 {
        self.record_bytes.get()
    }

    /// Access the discrete host tier, if this layer runs on a discrete GPU.
    pub const fn as_discrete(&self) -> Option<&DiscreteHost> {
        match &self.tier {
            HostTier::Unified { .. } => None,
            HostTier::Discrete(d) => Some(d),
        }
    }

    /// Mutable access to the discrete host tier, if this layer runs on a discrete GPU.
    pub fn as_discrete_mut(&mut self) -> Option<&mut DiscreteHost> {
        match &mut self.tier {
            HostTier::Unified { .. } => None,
            HostTier::Discrete(d) => Some(d),
        }
    }
}

/// Where a layer's file misses land, by who places its bank's records, and
/// the line of what that adds past their reads' end:
/// - `Host`: into a host tier beside a discrete device, the host's landing
///   line ([`FileLine`]): `n` landings `fixed + n · record` past the last
///   read.
/// - `Device`: into the bank on unified memory, by the step's landing
///   launch (`routed_land`), which converts each record as its read lands:
///   past the last read byte the last record's conversion remains, one
///   record of the device's convert line ([`RecordLine::seconds`] of 1),
///   unless conversion is the slower of the two, when it also holds what
///   `count` records' conversions run past the reads' (the first record
///   lands, and conversion begins, one record's read in).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum LandingLine {
    Host(FileLine),
    Device(RecordLine),
}

impl LandingLine {
    /// What `count` file misses requested together (one or more) add past
    /// their reads' end, each read taking `record_read_seconds` after the
    /// one before. `count` is at least one: nothing missed lands nothing.
    pub fn seconds(&self, count: u64, record_read_seconds: f64) -> f64 {
        assert!(count > 0, "a landing prices at least one miss");
        match self {
            Self::Host(file) => file.seconds(count),
            Self::Device(convert) => {
                let behind = convert.seconds(count) - (count - 1) as f64 * record_read_seconds;
                behind.max(convert.seconds(1))
            }
        }
    }
}

/// Where the route's policy words lie (`streaming_words.seismic`'s policy
/// after its home): how many there are, and the offset of each word the
/// cost function writes. The kernels' sources own the layout; the executor
/// states it from their constants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PolicyLayout {
    pub words: usize,
    pub cpu: usize,
    pub cpu_row: usize,
    pub handshake: usize,
    pub link: usize,
    pub link_contended: usize,
    pub link_row: usize,
    pub link_busy: usize,
    pub hit: usize,
    pub hit_row: usize,
    pub priced: usize,
}

/// A layer's CPU site as the route's policy reads it: none, its lines
/// pending, or its lines.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SiteLines<'a> {
    Unsited,
    Pending,
    Measured(&'a CpuLines),
}

/// A streamed layer's lines: the host's and the GPU's.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExpertLines {
    pub host: HostLines,
    pub gpu: GpuLines,
}

/// Some of the GPU's hits of a layer: `experts` distinct experts of `rows`
/// rows each (a mean, where it is one).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hits {
    pub experts: f64,
    pub rows: f64,
}

/// One distinct missed expert of a layer: its rows, and when its record is
/// whole in host memory, from the router: at once for a tier record, after
/// its read and landing for a file miss ([`ExpertLines::filed`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Miss {
    pub rows: f64,
    pub ready_seconds: f64,
}

/// Where a miss is computed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Site {
    Cpu,
    Link,
    Copy,
}

/// The pass a layer's misses are served in, which names the sites its graph
/// has: a decode step's route assigns each miss to the CPU or the GPU in
/// place (`assign`); a prompt group's pass moves each cold expert into the
/// GPU's memory behind its wait and computes it there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pass {
    Decode,
    Group,
}

/// Where each of a layer's misses was computed (in their order), when the
/// layer ended from its router, what that added to its step, and of the
/// GPU's queue the resident compute of the misses it moved first (their
/// `t_gpu(r)`, which a measured pass's compute already holds).
#[derive(Clone, Debug, PartialEq)]
pub struct ServedMisses {
    pub sites: Vec<Site>,
    pub end_seconds: f64,
    pub exposed: Exposed,
    pub moved_compute_seconds: f64,
}

/// What a layer's misses added to its step, by what held its end past its
/// hits ([`ExpertLines::serve`]): the GPU's queue (misses read over the
/// link in place), the CPU's experts past the GPU's queue, and the
/// handshake the CPU's queue carries past it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Exposed {
    pub gpu_seconds: f64,
    pub cpu_seconds: f64,
    pub handshake_seconds: f64,
}

impl Exposed {
    pub fn total(&self) -> f64 {
        self.gpu_seconds + self.cpu_seconds + self.handshake_seconds
    }
}

impl std::ops::Add for Exposed {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self {
            gpu_seconds: self.gpu_seconds + other.gpu_seconds,
            cpu_seconds: self.cpu_seconds + other.cpu_seconds,
            handshake_seconds: self.handshake_seconds + other.handshake_seconds,
        }
    }
}

#[cfg(test)]
impl ServedMisses {
    /// The misses served at `site`.
    pub fn at(&self, site: Site) -> usize {
        self.sites.iter().filter(|&&at| at == site).count()
    }
}

/// Result of scheduling decode misses onto the CPU or the GPU link
/// ([`ExpertLines::serve_decode`]).
pub(crate) struct DecodeSchedule {
    pub gpu_ns: f64,
    pub cpu_ns: f64,
    pub served_cpu: bool,
    pub link_count: u64,
}

impl DecodeSchedule {
    // Minimize latency, then release the CPU site sooner, use fewer
    // host records, and finally free the link queue sooner. Record
    // identities are canonicalized only after these objectives tie.
    fn objective(&self, other: &Self) -> std::cmp::Ordering {
        self.gpu_ns.max(self.cpu_ns).total_cmp(&other.gpu_ns.max(other.cpu_ns))
            .then_with(|| self.cpu_ns.total_cmp(&other.cpu_ns))
            .then_with(|| other.link_count.cmp(&self.link_count))
            .then_with(|| self.gpu_ns.total_cmp(&other.gpu_ns))
    }
}

impl ExpertLines {
    /// Contended link line when CPU-site runs concurrently with PCIe DMA:
    /// on discrete hosts `weights` is at least `self.gpu.link.weights`, keeping
    /// `self.gpu.link.row`; on unified memory equals `self.gpu.link`.
    pub fn contended_link_line(&self) -> PassLine {
        match self.host.tier {
            HostTier::Unified { .. } => self.gpu.link,
            HostTier::Discrete(discrete) => PassLine {
                weights: discrete.contended_link.max(self.gpu.link.weights),
                row: self.gpu.link.row,
            },
        }
    }

    /// Replace the landing line with a live observed [`LandingLine`] matching
    /// this layer's static [`HostTier`] topology (Exogenous E5).
    ///
    /// # Panics
    /// Where `observed` does not match this layer's static topology (`Device`
    /// for `Unified`, `Host` for `Discrete`).
    pub fn landed_by(self, observed: LandingLine) -> Self {
        let tier = match (self.host.tier, observed) {
            (HostTier::Unified { .. }, LandingLine::Device(landing)) => HostTier::Unified { landing },
            (HostTier::Discrete(discrete), LandingLine::Host(landing)) => {
                HostTier::Discrete(DiscreteHost { landing, ..discrete })
            }
            (tier, observed) => {
                panic!("invariant violated: observed landing {observed:?} incompatible with {tier:?}");
            }
        };
        Self { host: HostLines { tier, ..self.host }, ..self }
    }

    /// Replace the discrete CPU site's line with live observed request times
    /// (`[fixed, per expert]` seconds, Exogenous E5), keeping its row cost.
    /// No-op when CPU offload is disabled or on unified memory.
    pub fn sited(self, observed: [f64; 2]) -> Self {
        let HostTier::Discrete(mut discrete) = self.host.tier else {
            return self;
        };
        let CpuOffload::Enabled(cpu) = discrete.cpu else {
            return self;
        };
        let [fixed, expert] = observed;
        let (handshake, one) = (Nanoseconds::saturating(fixed), Nanoseconds::saturating(expert));
        discrete.cpu = CpuOffload::Enabled(CpuLines { handshake, expert: RowLine { one, ..cpu.expert } });
        Self { host: HostLines { tier: HostTier::Discrete(discrete), ..self.host }, ..self }
    }

    /// Replace the GPU's per-hit and per-link-miss costs with live observed
    /// block times (`[fixed, per hit, per link miss, per sited miss]` seconds,
    /// Exogenous E5), preserving load-time `baseline_dma` so runtime link
    /// inflation cannot trigger a positive-feedback loop.
    pub fn passed(self, observed: [f64; 4]) -> Self {
        let [_, hit, link, _] = observed;
        let refined = |line: PassLine, seconds: f64| PassLine { weights: Nanoseconds::saturating(seconds), ..line };
        Self {
            gpu: GpuLines {
                link: refined(self.gpu.link, link),
                resident: refined(self.gpu.resident, hit),
                ..self.gpu
            },
            ..self
        }
    }

    /// Update the link's observed promotion moves (`(link_seconds, records)`,
    /// Exogenous E5).
    pub fn moving(self, observed: (f64, f64)) -> Self {
        let (link, records) = observed;
        assert!(records.is_finite() && records >= 0., "a step's moved records: {records}");
        Self { gpu: GpuLines { moves: Moves { link: Nanoseconds::saturating(link), records }, ..self.gpu }, ..self }
    }

    /// What `rows` rows of one expert take past its first along `line`,
    /// in seconds: what a block's time holds beyond the expert of one row
    /// its line's term is.
    pub fn rows_past_first(line: &PassLine, rows: f64) -> f64 {
        (line.nanoseconds(rows) - line.nanoseconds(1.)) * 1e-9
    }

    /// What `count` file misses of the layer requested together add past
    /// their reads' end, at the one site its bank lands them.
    pub fn landed(&self, count: u64, record_read_seconds: f64) -> f64 {
        if count == 0 {
            return 0.;
        }
        match self.host.tier {
            HostTier::Unified { landing } => LandingLine::Device(landing).seconds(count, record_read_seconds),
            HostTier::Discrete(discrete) => LandingLine::Host(discrete.landing).seconds(count, record_read_seconds),
        }
    }

    /// When `count` file misses of the layer requested together are whole
    /// in the tier: their one read along `line` and their landing.
    pub fn filed(&self, line: &ReadLine, count: u64) -> f64 {
        let bytes = self.host.record_bytes();
        let record_read = line.transfer_seconds(bytes as f64);
        line.seconds(count * bytes) + self.landed(count, record_read)
    }

    /// Effective CPU lines for decode assignment on a discrete host, accounting
    /// for shared `HostRam` bus contention between PCIe DMA (`Link`) and CPU-site (`Cpu`).
    ///
    /// Returns `None` on unified memory (no discrete host tier) or when shared-bus
    /// contention leaves zero residual bandwidth for CPU service.
    pub fn effective_cpu_for(&self, cpu: CpuLines) -> Option<CpuLines> {
        let HostTier::Discrete(discrete) = self.host.tier else {
            return None;
        };
        let t_joint = discrete.joint_memory.max(discrete.memory);
        let t_joint_ns = t_joint.get();
        if t_joint_ns <= 0. || self.gpu.baseline_dma.get() <= 0. {
            return Some(cpu);
        }
        let t_dma_ns = self.gpu.dma_ns();
        let t_dma_eff_ns = (discrete.contended_link.get() - self.gpu.resident.weights.get()).max(t_dma_ns);
        if t_joint_ns >= t_dma_eff_ns {
            return None;
        }
        // Subtract concurrent DMA bandwidth before inverting the residual.
        // Both inputs are whole i32 policy words, so their product and
        // half-denominator fit u64. Round once to the nearest nanosecond.
        // Overstating service by clipping to the largest word is unsound.
        let joint = t_joint_ns as u64;
        let dma = t_dma_eff_ns as u64;
        let spare = dma - joint;
        let bus_ns = (joint * dma + spare / 2) / spare;
        let bus = Nanoseconds::try_from(u32::try_from(bus_ns).ok()?).ok()?;
        // Static policy words cannot reprice midway through a transfer.
        // Compare actual queue clocks at assignment: an existing backlog,
        // late release or row-heavy burst can make offload worthwhile.
        let effective_one = cpu.expert.one.max(bus);
        Some(CpuLines {
            expert: RowLine { one: effective_one, ..cpu.expert },
            handshake: cpu.handshake,
        })
    }

    /// [`Self::effective_cpu_for`] applied to the discrete tier's CPU offload.
    pub fn effective_cpu(&self) -> Option<CpuLines> {
        match self.host.tier {
            HostTier::Unified { .. } => None,
            HostTier::Discrete(discrete) => discrete.cpu.lines().and_then(|cpu| self.effective_cpu_for(cpu)),
        }
    }

    /// A work-conserving queue may take ready records in release order.
    /// Exchanging two inverted releases cannot increase its completion time.
    /// Compare the uncontended route separately: every path in the split
    /// frontier pays the contended rate for *all* its link records.
    pub(crate) fn serve_decode<T>(
        &self,
        hit_ns: f64,
        misses: impl IntoIterator<Item = (T, Miss)>,
        mut on_site: impl FnMut(T, Site),
    ) -> DecodeSchedule {
        let mut items: Vec<_> = misses.into_iter().collect();
        let link = self.contended_link_line();
        let flat = |m: &Miss| m.rows * link.row.get() <= link.weights.get();
        // Stable within equal prices. Linear records retain first-choice
        // order, as in routed_site_request's descending subset-sum update.
        items.sort_by(|(_, a), (_, b)| {
            a.ready_seconds.total_cmp(&b.ready_seconds)
                .then_with(|| flat(b).cmp(&flat(a)))
                .then_with(|| if flat(a) && flat(b) { a.rows.total_cmp(&b.rows) } else { std::cmp::Ordering::Equal })
        });
        let n = items.len();
        let busy = self.gpu.moves.link.get();
        let alone = items.iter().fold(hit_ns, |gpu, (_, m)| {
            gpu.max(m.ready_seconds * 1e9).max(busy) + self.gpu.link.nanoseconds(m.rows)
        });
        let mut best = DecodeSchedule { cpu_ns: 0., gpu_ns: alone, served_cpu: false, link_count: n as u64 };
        let Some(cpu) = self.effective_cpu() else {
            for (tag, _) in items {
                on_site(tag, Site::Link);
            }
            return best;
        };

        // Uniform rows with at most two releases have an allocation-free
        // crossing solver. Equal times form one tier, preserving first choice.
        let tier = items.partition_point(|(_, m)| m.ready_seconds == 0.);
        if let Some((_, last)) = items.last().filter(|(_, last)| {
            items.iter().all(|(_, m)| m.rows == last.rows && (m.ready_seconds == 0. || m.ready_seconds == last.ready_seconds))
        }) {
            let (schedule, early) = self.uniform_assignment(hit_ns, tier as u64, (n-tier) as u64, last.rows, last.ready_seconds);
            let late = n as u64 - schedule.link_count - early;
            for (i, (tag, _)) in items.into_iter().enumerate() {
                let assigned = (i as u64) < early || (i >= tier && ((i-tier) as u64) < late);
                on_site(tag, if assigned { Site::Cpu } else { Site::Link });
            }
            return schedule;
        }

        // Heterogeneous real-valued estimates and arbitrary releases need
        // both queue clocks. Keep the handshake-pending state separate.
        // For fixed host count, every future extension is monotone in both
        // clocks. A later release can erase strict clock advantages, so only
        // prune when the canonical witness is also no worse in that case.
        #[derive(Clone)]
        struct Label {
            gpu: f64,
            cpu: f64,
            flat: usize,
            assigned: Vec<usize>,
        }
        impl Label {
            fn witness(&self, other: &Self) -> std::cmp::Ordering {
                other.flat.cmp(&self.flat)
                    .then_with(|| self.assigned.iter().rev().cmp(other.assigned.iter().rev()))
            }
        }
        let mut frontier = vec![Label { gpu: hit_ns, cpu: 0., flat: 0, assigned: Vec::new() }];
        for (index, (_, miss)) in items.iter().enumerate() {
            let ready = miss.ready_seconds * 1e9;
            let mut next = Vec::with_capacity(frontier.len() * 2);
            for mut on_link in frontier {
                let mut on_cpu = on_link.clone();
                on_link.gpu = on_link.gpu.max(ready).max(busy) + link.nanoseconds(miss.rows);
                on_cpu.cpu = on_cpu.cpu.max(ready) + cpu.expert.nanoseconds(miss.rows)
                    + if on_cpu.assigned.is_empty() { cpu.handshake.get() } else { 0. };
                on_cpu.assigned.push(index);
                on_cpu.flat += usize::from(flat(miss));
                next.extend([on_link, on_cpu]);
            }
            next.sort_unstable_by(|a,b| a.assigned.len().cmp(&b.assigned.len())
                .then_with(|| a.cpu.total_cmp(&b.cpu))
                .then_with(|| a.gpu.total_cmp(&b.gpu))
                .then_with(|| a.witness(b)));
            let mut keep: Vec<Label> = Vec::new();
            let mut base = 0;
            let mut last = None;
            // A queue may still be serving the early batch even after
            // its peer took a late job at this same release time.
            let delayed = items[index + 1..].last().is_some_and(|(_, m)| m.ready_seconds > 0.);
            for candidate in next {
                let count = candidate.assigned.len();
                if last != Some(count) {
                    base = keep.len();
                    last = Some(count);
                }
                let dominated = if delayed {
                    keep[base..].iter().any(|p| p.gpu <= candidate.gpu && p.witness(&candidate).is_le())
                } else {
                    keep[base..].last().is_some_and(|p| p.gpu <= candidate.gpu)
                };
                if !dominated {
                    keep.push(candidate);
                }
            }
            frontier = keep;
        }
        let mut chosen: Option<Label> = None;
        for label in frontier {
            if label.assigned.is_empty() {
                continue;
            }
            let candidate = DecodeSchedule {
                cpu_ns: label.cpu, gpu_ns: label.gpu, served_cpu: true,
                link_count: (n-label.assigned.len()) as u64,
            };
            let order = candidate.objective(&best);
            if order.is_lt() || (order.is_eq() && chosen.as_ref().is_some_and(|old| label.witness(old).is_lt())) {
                best = candidate;
                chosen = Some(label);
            }
        }
        let mut assigned = chosen.iter().flat_map(|p| p.assigned.iter().copied()).peekable();
        for (index, (tag,_)) in items.into_iter().enumerate() {
            on_site(tag, if assigned.next_if_eq(&index).is_some() { Site::Cpu } else { Site::Link });
        }
        best
    }

    pub(crate) fn serve_decode_uniform(
        &self,
        hit_ns: f64,
        tier: u64,
        file: u64,
        rows: f64,
        file_ready_seconds: f64,
    ) -> DecodeSchedule {
        self.uniform_assignment(hit_ns, tier, file, rows, file_ready_seconds).0
    }

    /// Allocate early and late jobs independently. For fixed early CPU count
    /// the CPU clock is nondecreasing in the late count, the GPU clock
    /// nonincreasing. The last point before crossing and the first after
    /// suffice. The zero-link-cost plateau also includes the first legal
    /// count. Across positive early counts the crossing only moves left.
    /// The first CPU record pays one handshake after its release.
    fn uniform_assignment(
        &self, hit_ns: f64, tier: u64, file: u64, rows: f64, file_ready_seconds: f64,
    ) -> (DecodeSchedule, u64) {
        let total = tier + file;
        let ready = file_ready_seconds * 1e9;
        let gpu_finish = |early: u64, late: u64, ns: f64| {
            let mut gpu = hit_ns;
            if early > 0 {
                gpu = gpu.max(self.gpu.moves.link.get()) + early as f64 * ns;
            }
            if late > 0 {
                gpu = gpu.max(ready).max(self.gpu.moves.link.get()) + late as f64 * ns;
            }
            gpu
        };
        let mut best = DecodeSchedule {
            gpu_ns: gpu_finish(tier,file,self.gpu.link.nanoseconds(rows)),
            cpu_ns: 0., served_cpu: false, link_count: total,
        };
        let Some(cpu) = self.effective_cpu() else { return (best, 0) };
        let link = self.contended_link_line().nanoseconds(rows);
        let service = cpu.expert.nanoseconds(rows);
        let mut selected = 0;
        let mut cross = file;
        for early in 0..=tier {
            let first = u64::from(early == 0);
            if first > file { continue; }
            if early == 1 { cross = file; }
            let at = |late: u64| {
                let start = if early == 0 { ready } else { 0. };
                let host = start + cpu.handshake.get() + early as f64 * service;
                DecodeSchedule {
                    cpu_ns: if late == 0 { host } else { host.max(ready) + late as f64 * service },
                    gpu_ns: gpu_finish(tier-early, file-late, link),
                    served_cpu: true, link_count: total-early-late,
                }
            };
            while cross > first {
                let prev = at(cross-1);
                if prev.cpu_ns < prev.gpu_ns { break; }
                cross -= 1;
            }
            for late in [first, cross.saturating_sub(1).max(first), cross] {
                let candidate = at(late);
                let order = candidate.objective(&best);
                if order.is_lt() || (order.is_eq() && early > selected) {
                    selected = early;
                    best = candidate;
                }
            }
        }
        (best, selected)
    }

    /// The layer's distinct missed experts served in `pass` beside its GPU
    /// `hits` (each expert at its resident line). Decode preserves the
    /// input identity of every record across both ordered service queues.
    pub fn serve(&self, pass: Pass, hits: &[Hits], misses: &[Miss]) -> ServedMisses {
        let hit = hits.iter().map(|hits| hits.experts * self.gpu.resident.nanoseconds(hits.rows)).sum::<f64>();
        if pass == Pass::Group {
            // The fill moves each expert once it is whole in host memory,
            // earliest-ready first, over the link from a host tier (none
            // without one: unified memory's pass reads the bank's records in
            // place), then the pass computes the hits and the moved experts.
            let move_ns = match self.host.tier {
                HostTier::Discrete(_) => self.gpu.link.weights.get(),
                HostTier::Unified { .. } => 0.,
            };
            let mut ready: Vec<f64> = misses.iter().map(|miss| miss.ready_seconds * 1e9).collect();
            ready.sort_by(f64::total_cmp);
            let moves = ready.into_iter().fold(0f64, |moves, ready_ns| moves.max(ready_ns) + move_ns);
            let moved = misses.iter().map(|miss| self.gpu.resident.nanoseconds(miss.rows)).sum::<f64>();
            let exposed = Exposed { gpu_seconds: (moves + moved) * 1e-9, ..Exposed::default() };
            let end_seconds = (moves + hit + moved) * 1e-9;
            return ServedMisses { sites: vec![Site::Copy; misses.len()], end_seconds, exposed, moved_compute_seconds: moved * 1e-9 };
        }
        let mut sites = vec![Site::Link; misses.len()];
        let DecodeSchedule { gpu_ns: gpu, cpu_ns: cpu, served_cpu: served, .. } =
            self.serve_decode(hit, misses.iter().copied().enumerate(), |index, site| sites[index] = site);
        // The CPU's queue carries the handshake once it served any: of what
        // it ran past the GPU's, its experts' part shown first, the
        // handshake's the rest.
        let handshake = match (served, self.host.as_discrete().and_then(|d| d.cpu.lines())) {
            (true, Some(lines)) => lines.handshake.get(),
            _ => 0.,
        };
        let past = (cpu - gpu).max(0.);
        let experts = (cpu - handshake - gpu).max(0.);
        let exposed = Exposed { gpu_seconds: (gpu - hit) * 1e-9, cpu_seconds: experts * 1e-9, handshake_seconds: (past - experts) * 1e-9 };
        ServedMisses { sites, end_seconds: gpu.max(cpu) * 1e-9, exposed, moved_compute_seconds: 0. }
    }

    /// When a prompt group's pass has `misses`, its layer's cold experts,
    /// in the GPU's memory, from their requests: their group pass served
    /// with no hits ([`Self::serve`]), less the resident compute it carries,
    /// which the pass's measured compute holds. No miss's rows enter it.
    pub fn staged(&self, misses: &[Miss]) -> f64 {
        let served = self.serve(Pass::Group, &[], misses);
        served.end_seconds - served.moved_compute_seconds
    }

    /// When a prompt group's pass has `tiered` host-tier misses (ready at 0)
    /// and `filed` file misses (ready after [`Self::filed`]) in the GPU's
    /// memory, from their requests: [`Self::staged`] (`Pass::Group`) without
    /// resident compute. Single owner shared by runtime `Stages` and plan-time
    /// [`crate::BankPrices::prompt_seconds`].
    pub fn group_stage(&self, line: &ReadLine, tiered: u64, filed: u64) -> f64 {
        self.group_stage_with_dma(line, TierTransfer::for_host(&self.host.tier), tiered, filed)
    }

    /// [`Self::group_stage`], pricing host-tier fills along `tier_transfer`
    /// (measured CE H2D DMA capped at `self.gpu.link.weights` for
    /// [`TierTransfer::DiscreteDma`], GPU link line for
    /// [`TierTransfer::LinkZeroCopy`], or in-place for
    /// [`TierTransfer::UnifiedInPlace`]).
    pub fn group_stage_with_dma(
        &self,
        line: &ReadLine,
        tier_transfer: TierTransfer,
        tiered: u64,
        filed: u64,
    ) -> f64 {
        tier_transfer.assert_matches_tier(&self.host.tier);
        if tiered == 0 && filed == 0 {
            return 0.;
        }
        let filed_seconds = match filed {
            0 => 0.,
            count => self.filed(line, count),
        };
        let mut lines = *self;
        if let TierTransfer::DiscreteDma(dma) = tier_transfer {
            let dma_ns = dma.transfer_seconds(lines.host.record_bytes() as f64) * 1e9;
            if dma_ns.is_finite() && dma_ns > 0.0 && dma_ns < lines.gpu.link.weights.get() {
                if let Ok(weights) = Nanoseconds::try_from(dma_ns.round() as u32) {
                    lines.gpu.link.weights = weights;
                }
            }
        }
        let misses: Vec<Miss> = std::iter::repeat_n(0., tiered as usize)
            .chain(std::iter::repeat_n(filed_seconds, filed as usize))
            .map(|ready_seconds| Miss { rows: 1., ready_seconds })
            .collect();
        lines.staged(&misses)
    }

    /// Static unpriced policy words before calibrated lines exist: clears
    /// `POLICY_PRICED` so every miss runs on the GPU path with CPU-site off.
    pub fn unpriced_policy(layout: &PolicyLayout) -> Vec<(usize, i32)> {
        vec![(layout.priced, 0)]
    }

    /// The policy words of this calibrated layer's lines (`streaming_words.seismic`'s
    /// policy after its home), each `(word, value)` at `layout`'s offsets:
    /// POLICY_PRICED set, and the GPU's words and a site's effective CPU words
    /// ([`Self::effective_cpu_for`]) written once CPU site lines are measured
    /// (or unsited) and shared-bus contention leaves spare headroom; else
    /// POLICY_PRICED clear and no line written.
    pub fn policy(&self, layout: &PolicyLayout, site: SiteLines<'_>) -> Vec<(usize, i32)> {
        let mut words = Vec::with_capacity(layout.words);
        let (cpu, emit_gpu, priced) = match site {
            SiteLines::Unsited => (None, true, true),
            SiteLines::Measured(cpu) => match self.effective_cpu_for(*cpu) {
                Some(effective) => (Some(effective), true, true),
                None => (None, false, false),
            },
            SiteLines::Pending => (None, false, false),
        };
        if let Some(cpu) = cpu {
            words.extend([(layout.cpu, cpu.expert.one), (layout.cpu_row, cpu.expert.row.bound()), (layout.handshake, cpu.handshake)]);
        }
        if emit_gpu {
            words.extend([
                (layout.link, self.gpu.link.weights),
                (layout.link_contended, self.contended_link_line().weights),
                (layout.link_row, self.gpu.link.row),
                (layout.link_busy, self.gpu.moves.link),
                (layout.hit, self.gpu.resident.weights),
                (layout.hit_row, self.gpu.resident.row),
            ]);
        }
        let mut words = words.into_iter().map(|(word, line)| (word, line.word())).collect::<Vec<_>>();
        words.push((layout.priced, i32::from(priced)));
        words
    }
}

#[cfg(any(test, feature = "fixtures"))]
impl ExpertLines {
    /// The record bytes [`Self::reference`] states its bandwidth terms at.
    pub const REFERENCE_RECORD: u64 = 1_930_000;

    /// The reference RTX 3090 host's lines over records of `record_bytes` bytes,
    /// stored and resident alike, which fixtures price by.
    pub fn reference(record_bytes: u64) -> Self {
        let record = NonZeroU64::new(record_bytes).expect("reference record_bytes must be non-zero");
        let ns = |nanoseconds: u32| Nanoseconds::try_from(nanoseconds).expect("a fixture line");
        let rate = |nanoseconds: u64| {
            let reference = Self::REFERENCE_RECORD;
            let scaled = (nanoseconds * record_bytes + reference / 2) / reference;
            ns(u32::try_from(scaled).expect("a fixture line within u32 nanoseconds"))
        };
        let link = PassLine { weights: rate(86_000), row: ns(100) };
        let resident = PassLine { weights: rate(5_000), row: ns(100) };
        let cpu = CpuLines {
            expert: RowLine { one: rate(40_000), row: RowCost::Measured(ns(1_000)) },
            handshake: ns(4_000),
        };
        Self {
            host: HostLines::discrete(
                DiscreteHost::uncontended(
                    CpuOffload::Enabled(cpu),
                    rate(38_000),
                    link.weights,
                    ZERO_FILE_LINE,
                ),
                record,
            ),
            gpu: GpuLines::new(link, resident),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines() -> ExpertLines {
        ExpertLines::reference(ExpertLines::REFERENCE_RECORD)
    }

    #[test]
    fn tier_demand_charges_resident_service_and_whole_round_trip() {
        let mut gpu = lines().gpu;
        let transfer = ReadLine::new(1e-6, 1e-9).unwrap();
        gpu.link = PassLine::of(10e-6, 1e-6).unwrap();
        gpu.resident = PassLine::of(2e-6, 4e-6).unwrap();
        assert!(gpu.demand_beats_direct(transfer, 3999, 1e-6));
        assert!(!gpu.demand_beats_direct(transfer, 4000, 1e-6), "direct wins ties");
        assert!(!gpu.demand_beats_direct(transfer, 3999, 0.));
        assert!(!gpu.demand_beats_direct(transfer, 3999, f64::NAN));
        assert!(!gpu.demand_beats_direct(transfer, 0, 1e-6));
        gpu.moves.link = Nanoseconds::of(1e-6).unwrap();
        assert!(!gpu.demand_beats_direct(transfer, 3999, 1e-6));
    }

    /// Reference lines without shared `HostRam` bus contention (`memory = 0 ns`),
    /// for testing pure two-queue makespan and handshake arithmetic.
    fn uncontended_lines() -> ExpertLines {
        let mut base = lines();
        if let Some(d) = base.host.as_discrete_mut() {
            d.memory = Nanoseconds(0);
            d.joint_memory = Nanoseconds(0);
        }
        base
    }

    fn misses(count: usize, rows: f64) -> Vec<Miss> {
        vec![Miss { rows, ready_seconds: 0. }; count]
    }

    /// `experts` hits of one row: 5 µs each.
    fn hits(experts: f64) -> [Hits; 1] {
        [Hits { experts, rows: 1. }]
    }

    /// The CPU takes misses while it ends no later than the link: three of
    /// one row end at 4 + 3 · 40 = 124 µs against 45 µs of hits, the link
    /// 131; a fourth would end the CPU at 164, so the link takes it.
    #[test]
    fn the_cpu_takes_misses_while_it_ends_no_later_than_the_link() {
        let lines = uncontended_lines();
        let three = lines.serve(Pass::Decode, &hits(9.), &misses(3, 1.));
        assert_eq!(three.at(Site::Cpu), 3, "{three:?}");
        assert!((three.exposed.total() - (124e-6 - 45e-6)).abs() < 1e-12, "{three:?}");
        // The CPU's queue held the end past the GPU's hits: its experts
        // 75 µs of it, the handshake the other 4.
        assert_eq!(three.exposed.gpu_seconds, 0.);
        assert!((three.exposed.cpu_seconds - 75e-6).abs() < 1e-12, "{three:?}");
        assert!((three.exposed.handshake_seconds - 4e-6).abs() < 1e-12, "{three:?}");
        let four = lines.serve(Pass::Decode, &hits(9.), &misses(4, 1.));
        assert_eq!((four.at(Site::Cpu), four.at(Site::Link)), (3, 1), "{four:?}");
        assert!((four.end_seconds - 131e-6).abs() < 1e-12, "{four:?}");
        // The link's queue held the end: the GPU's part alone.
        assert!((four.exposed.gpu_seconds - (131e-6 - 45e-6)).abs() < 1e-12, "{four:?}");
        assert_eq!((four.exposed.cpu_seconds, four.exposed.handshake_seconds), (0., 0.));
        let none = lines.serve(Pass::Decode, &hits(9.), &[]);
        assert_eq!(none.exposed, Exposed::default());
    }

    /// The link's moves hold it before the layer's reads in place: four
    /// misses beside 45 µs of hits split three to the CPU and one to the
    /// link on an idle link (131 µs), but behind 100 µs of moves a read in
    /// place ends at 186 µs, so the CPU takes the fourth too (164 µs); a
    /// layer that reads nothing in place never waits for the moves.
    #[test]
    fn moves_on_the_link_send_misses_to_the_cpu() {
        let lines = uncontended_lines().moving((100e-6, 0.5));
        assert_eq!(lines.gpu.moves, Moves { link: Nanoseconds(100_000), records: 0.5 });
        let four = lines.serve(Pass::Decode, &hits(9.), &misses(4, 1.));
        assert_eq!(four.at(Site::Cpu), 4, "{four:?}");
        assert!((four.end_seconds - 164e-6).abs() < 1e-12, "{four:?}");
        let mut unsited = lines;
        unsited.host.as_discrete_mut().unwrap().cpu = CpuOffload::Disabled;
        let one = unsited.serve(Pass::Decode, &hits(9.), &misses(1, 1.));
        assert!((one.end_seconds - 186e-6).abs() < 1e-12, "{one:?}");
        assert_eq!(unsited.serve(Pass::Decode, &hits(9.), &[]).exposed, Exposed::default());
    }

    /// The handshake is the CPU's first miss's: one miss beside 45 µs of
    /// hits ends at 44 µs, hidden whole.
    #[test]
    fn the_hits_hide_the_cpus_work_and_its_handshake() {
        let lines = uncontended_lines();
        let one = lines.serve(Pass::Decode, &hits(9.), &misses(1, 1.));
        assert_eq!(one.sites, [Site::Cpu]);
        assert_eq!(one.exposed, Exposed::default());
        // Beside 40 µs of hits the handshake shows, the expert hidden.
        let shown = lines.serve(Pass::Decode, &hits(8.), &misses(1, 1.));
        assert_eq!(shown.exposed.cpu_seconds, 0.);
        assert!((shown.exposed.handshake_seconds - 4e-6).abs() < 1e-12, "{shown:?}");
    }

    #[test]
    fn exact_site_record_multiplicities_and_release_crossings() {
        let ns = |n: u32| Nanoseconds::try_from(n).unwrap();
        let mut lines = uncontended_lines();
        lines.gpu.link = PassLine { weights: ns(4), row: ns(4) };
        lines.gpu.moves.link = ns(1);
        lines.host.as_discrete_mut().unwrap().contended_link = ns(4);
        lines.host.as_discrete_mut().unwrap().cpu = CpuOffload::Enabled(CpuLines {
            expert: RowLine { one: ns(4), row: RowCost::Measured(ns(1)) },
            handshake: ns(1),
        });
        let mut demand = misses(2, 1.);
        demand[1].rows = 3.;
        let served = lines.serve(Pass::Decode, &[], &demand);
        assert_eq!(served.sites, [Site::Link, Site::Cpu]);
        assert_eq!(served.end_seconds, 7. * 1e-9);

        // Enumerate every subset independently, including tie resources,
        // delayed file queues, and both signs of the CPU intercept.
        for (one, slope, row, contended) in [(4, 1, 4, 4), (2, 5, 2, 5), (3, 0, 1, 8)] {
            let cpu = CpuLines {
                expert: RowLine { one: ns(one), row: RowCost::Measured(ns(slope)) },
                handshake: ns(1),
            };
            lines.host.as_discrete_mut().unwrap().cpu = CpuOffload::Enabled(cpu);
            lines.gpu.link.row = ns(row);
            lines.host.as_discrete_mut().unwrap().contended_link = ns(contended);
            for n in 1usize..=5 {
                for tier in 0..=n {
                    for busy in [1, 13] {
                        lines.gpu.moves.link = ns(busy);
                        for pattern in 0..(1usize << n) {
                            let batch: Vec<_> = (0..n).map(|i| Miss {
                                rows: if pattern >> i & 1 == 0 { 1. } else { 3. },
                                ready_seconds: if i < tier { 0. } else { 16. * 1e-9 },
                            }).collect();
                            let eval = |mask: usize| {
                                let mut host = 0u64;
                                let mut gpu = 0u64;
                                let mut count = 0u32;
                                for (i, m) in batch.iter().enumerate() {
                                    let ready = if i < tier { 0 } else { 16 };
                                    if mask >> i & 1 == 1 {
                                        host = host.max(ready) + u64::from(count == 0) + cpu.expert.nanoseconds(m.rows) as u64;
                                        count += 1;
                                    } else {
                                        let floor = if mask == 0 { 4 } else { contended };
                                        gpu = gpu.max(ready).max(busy as u64) + floor.max(row * m.rows as u32) as u64;
                                    }
                                }
                                (host.max(gpu), host, count, gpu)
                            };
                            let mut order: Vec<_> = (0..n).collect();
                            let is_flat = |i: usize| row * batch[i].rows as u32 <= contended;
                            order.sort_by_key(|&i| (i >= tier, !is_flat(i), if is_flat(i) { batch[i].rows as u32 } else { 0 }));
                            let key = |mask: usize| {
                                let mut flats = 0;
                                let mut id = 0;
                                for (rank, &i) in order.iter().enumerate() {
                                    if mask >> i & 1 != 0 {
                                        flats += usize::from(is_flat(i));
                                        id |= 1usize << rank;
                                    }
                                }
                                (eval(mask), std::cmp::Reverse(flats), id)
                            };
                            let optimum = (0..(1usize << n)).min_by_key(|&mask| key(mask)).unwrap();
                            let answer = lines.serve(Pass::Decode, &[], &batch);
                            let mask = answer.sites.iter().enumerate().fold(0, |bits, (i, site)| {
                                bits | (usize::from(*site == Site::Cpu) << i)
                            });
                            assert_eq!(mask, optimum, "batch={batch:?}, lines={lines:?}");
                            assert!((answer.end_seconds * 1e9 - eval(optimum).0 as f64).abs() < 1e-9);
                        }
                    }
                }
            }
        }
    }

    /// Fewest-rows-first assigns cheap 1-row misses to CPU while multi-row
    /// misses stay on GPU where extra rows are free over the link.
    #[test]
    fn fewest_rows_first_assigns_one_row_misses_to_cpu_before_multi_row() {
        let ns = |v: u32| Nanoseconds::try_from(v).unwrap();
        let link = PassLine { weights: ns(100_000), row: ns(100) };
        let resident = PassLine { weights: ns(5_000), row: ns(100) };
        let lines = ExpertLines {
            host: HostLines::discrete(
                DiscreteHost::uncontended(
                    CpuOffload::Enabled(CpuLines {
                        expert: RowLine { one: ns(60_000), row: RowCost::Measured(ns(40_000)) },
                        handshake: ns(0),
                    }),
                    ns(0),
                    link.weights,
                    ZERO_FILE_LINE,
                ),
                NonZeroU64::new(1).unwrap(),
            ),
            gpu: GpuLines::new(link, resident),
        };
        let served = lines.serve(
            Pass::Decode,
            &[],
            &[Miss { rows: 2., ready_seconds: 0. }, Miss { rows: 1., ready_seconds: 0. }],
        );
        assert_eq!(served.sites, [Site::Link, Site::Cpu], "{served:?}");
    }

    /// Wide experts (a prompt's) go to the GPU, the CPU's line rising with
    /// their rows; without a CPU site every miss is read in place.
    #[test]
    fn wide_experts_and_layers_without_a_site_read_in_place() {
        let lines = lines();
        let wide = lines.serve(Pass::Decode, &[], &misses(2, 512.));
        assert_eq!(wide.at(Site::Link), 2, "{wide:?}");
        let mut unsited = lines;
        unsited.host.as_discrete_mut().unwrap().cpu = CpuOffload::Disabled;
        let in_place = unsited.serve(Pass::Decode, &hits(9.), &misses(3, 1.));
        assert_eq!(in_place.at(Site::Link), 3);
        assert!((in_place.exposed.gpu_seconds - 3. * 86e-6).abs() < 1e-12);
        assert_eq!((in_place.exposed.cpu_seconds, in_place.exposed.handshake_seconds), (0., 0.));
    }

    /// A prompt group's fill moves each cold expert over the link behind its
    /// pass's wait, then the pass computes hits and moved experts resident:
    /// two tier experts of 300 rows beside 9 hits (45 µs) end at 2 · 86 +
    /// 45 + 2 · 30 µs. Their stage is when both are moved, their compute
    /// aside: 2 · 86 µs, and a file expert's after its landing.
    #[test]
    fn a_group_moves_its_cold_experts_and_computes_them_resident() {
        let lines = lines();
        let group = lines.serve(Pass::Group, &hits(9.), &misses(2, 300.));
        assert_eq!(group.at(Site::Copy), 2, "{group:?}");
        assert!((group.end_seconds - (45e-6 + 2. * 116e-6)).abs() < 1e-12, "{group:?}");
        assert!((group.moved_compute_seconds - 60e-6).abs() < 1e-12, "{group:?}");
        assert!((lines.staged(&misses(2, 300.)) - 172e-6).abs() < 1e-12);
        let filed = [Miss { rows: 300., ready_seconds: 1e-3 }];
        assert!((lines.staged(&filed) - (1e-3 + 86e-6)).abs() < 1e-12);
        assert_eq!(lines.staged(&[]), 0.);
    }

    /// A file miss waits for its read and landing before any site.
    #[test]
    fn a_file_miss_waits_for_its_landing() {
        let lines = uncontended_lines();
        let line = ReadLine::new(200e-6, 1. / 6e9).unwrap();
        let ready = lines.filed(&line, 1);
        assert!((ready - (200e-6 + 1_930_000. / 6e9)).abs() < 1e-12);
        let served = lines.serve(Pass::Decode, &hits(9.), &[Miss { rows: 1., ready_seconds: ready }]);
        assert!((served.end_seconds - (ready + 44e-6)).abs() < 1e-9, "{served:?}");
    }

    /// The GPU's per-hit and per-link-miss costs as sampled blocks took
    /// replace the resident and link lines' weights, their row costs kept,
    /// a term past a policy word at a word's most; none observed keeps the
    /// job's.
    #[test]
    fn the_gpu_lines_are_what_sampled_blocks_took() {
        let lines = lines();
        let passed = lines.passed([100e-6, 20e-6, 300e-6, 50e-6]);
        assert_eq!((passed.gpu.resident.weights.get(), passed.gpu.link.weights.get()), (20_000., 300_000.));
        assert_eq!((passed.gpu.resident.row, passed.gpu.link.row), (lines.gpu.resident.row, lines.gpu.link.row));
        assert_eq!(lines.passed([100e-6, 20e-6, 5., 0.]).gpu.link.weights.word(), i32::MAX);
    }

    /// Rows past an expert's first along a GPU line are what its arithmetic
    /// takes past its record's read: none while the read is the slower.
    #[test]
    fn rows_past_an_experts_first_are_its_arithmetic_past_its_read() {
        let line = PassLine::of(10e-6, 4e-6).unwrap();
        assert_eq!(ExpertLines::rows_past_first(&line, 1.), 0.);
        assert_eq!(ExpertLines::rows_past_first(&line, 2.), 0.);
        assert!((ExpertLines::rows_past_first(&line, 5.) - 10e-6).abs() < 1e-15);
    }

    /// The CPU site's line as its requests took replaces the job's where a
    /// site serves, its row cost kept, a term past a policy word at a word's
    /// most; a layer without a site, or none observed, keeps its lines.
    #[test]
    fn the_site_line_is_what_its_requests_took() {
        let lines = lines();
        let sited = lines.sited([30e-6, 400e-6]);
        let cpu = sited.host.as_discrete().unwrap().cpu.lines().unwrap();
        assert_eq!((cpu.handshake.get(), cpu.expert.one.get()), (30_000., 400_000.));
        assert_eq!(cpu.expert.row, lines.host.as_discrete().unwrap().cpu.lines().unwrap().expert.row);
        let slow = lines.sited([30e-6, 5.]).host.as_discrete().unwrap().cpu.lines().unwrap();
        assert_eq!(slow.expert.one.word(), i32::MAX);
        let mut unsited = lines;
        unsited.host.as_discrete_mut().unwrap().cpu = CpuOffload::Disabled;
        assert_eq!(unsited.sited([30e-6, 400e-6]), unsited);
    }

    /// The policy words are the lines' nanoseconds; the GPU's and
    /// POLICY_PRICED only once every line the assignment reads is priced,
    /// the CPU's only of a site, whose pending lines leave the layer
    /// unpriced (every miss on the GPU's path).
    #[test]
    fn the_policy_words_are_the_measured_lines() {
        let lines = uncontended_lines();
        // A layout of its own: each word at an offset no other takes.
        let layout = PolicyLayout { words: 11, cpu: 0, cpu_row: 1, handshake: 2, link: 3, link_contended: 9, link_row: 4, link_busy: 8, hit: 5, hit_row: 6, priced: 7 };
        let words = |l: &ExpertLines, site| l.policy(&layout, site).into_iter().collect::<std::collections::BTreeMap<_, _>>();
        let word = |offset: usize| offset;
        let sited = SiteLines::Measured(lines.host.as_discrete().unwrap().cpu.as_lines().unwrap());
        let both = words(&lines, sited);
        assert_eq!(both[&word(layout.cpu)], 40_000);
        assert_eq!(both[&word(layout.cpu_row)], 1_000);
        assert_eq!(both[&word(layout.handshake)], 4_000);
        assert_eq!(both[&word(layout.link)], 86_000);
        assert_eq!(both[&word(layout.link_busy)], 0, "nothing moves");
        assert_eq!(both[&word(layout.hit_row)], 100);
        assert_eq!(both[&word(layout.priced)], 1);
        // With shared HostRam contention (`memory = 38 µs`, `dma = 86 - 5 = 81 µs`),
        // POLICY_CPU_NS reflects the spare-headroom marginal cost `71_581 ns`.
        let contended = self::lines();
        let contended_words = words(&contended, SiteLines::Measured(contended.host.as_discrete().unwrap().cpu.as_lines().unwrap()));
        assert_eq!(contended_words[&word(layout.cpu)], 71_581);
        assert_eq!(contended_words[&word(layout.priced)], 1);
        let unpriced: std::collections::BTreeMap<_, _> = ExpertLines::unpriced_policy(&layout).into_iter().collect();
        assert_eq!(unpriced[&word(layout.priced)], 0);
        assert!(!unpriced.contains_key(&word(layout.link)));
        assert!(!unpriced.contains_key(&word(layout.cpu)));
        let pending = words(&lines, SiteLines::Pending);
        assert_eq!(pending[&word(layout.priced)], 0);
        assert!(!pending.contains_key(&word(layout.link)) && !pending.contains_key(&word(layout.cpu)));
        let unsited = words(&lines, SiteLines::Unsited);
        assert_eq!(unsited[&word(layout.priced)], 1);
        assert!(!unsited.contains_key(&word(layout.cpu)));
        assert_eq!(Nanoseconds::of(1.6e-9), Ok(Nanoseconds(2)));
        assert_eq!(Nanoseconds::of(10.), Err(LineError(10.)));
    }

    /// Exact samples of the given resolution.
    fn sampled(seconds: impl Fn(usize, usize) -> f64, resolution: f64) -> impl Fn(&[(usize, usize)]) -> Result<Vec<Sample>, String> {
        move |requests: &[(usize, usize)]| Ok(requests.iter().map(|&(experts, rows)| Sample { seconds: seconds(experts, rows), resolution }).collect())
    }

    /// The CPU's requests give its terms: the handshake a request of no
    /// entries, an expert the decode's experts of one row beyond it, a row
    /// one expert's rows beyond its first.
    #[test]
    fn the_cpu_lines_run_through_its_requests() {
        let measure = sampled(|experts, rows| 3e-6 + experts as f64 * (40e-6 + rows.saturating_sub(1) as f64 * 2e-6), 0.);
        let lines = CpuLines::measured(8, 4, &measure).unwrap();
        assert_eq!(lines.handshake.get(), 3_000.);
        assert_eq!((lines.expert.one.get(), lines.expert.row), (40_000., RowCost::Measured(Nanoseconds(2_000))));
        assert_eq!(CpuLines::measured(8, 1, &measure), Err(CpuLinesError::Narrow { experts: 8, rows: 1 }));
        // An expert that costs nothing past the handshake refuses the lines.
        let free = sampled(|_, _| 2e-6, 0.);
        assert!(matches!(CpuLines::measured(8, 4, &free), Err(CpuLinesError::Falling { .. })));
    }

    /// A request's sample is its fastest time, resolved to the next
    /// fastest: noise past them (a slow first request, a preempted one)
    /// moves neither.
    #[test]
    fn a_sample_is_the_fastest_resolved_to_the_next() {
        let noisy = [412e-6, 383e-6, 391e-6, 2.1e-3, 382e-6, 395e-6];
        assert_eq!(Sample::of(&noisy), Some(Sample { seconds: 382e-6, resolution: 383e-6 - 382e-6 }));
        assert_eq!(Sample::of(&[382e-6]), None);
    }

    /// A row slope within its points' resolution is that resolution's
    /// bound, not a refusal: an RTX 3090's Vulkan group (one expert of one
    /// row 382 µs, eight 1418 µs, one of eight rows 337 µs, a handshake of
    /// 8.4 µs), whose eight rows measured faster than one, with each point
    /// resolved to 60 µs, is a row of at most 120/7 µs, priced so. A slope
    /// past the resolution is measured.
    #[test]
    fn a_row_within_its_resolution_is_bounded_by_it() {
        let point = |experts: usize, rows: usize| match (experts, rows) {
            (0, 0) => 8.4e-6,
            (1, 1) => 382e-6,
            (8, 1) => 1418e-6,
            _ => 337e-6,
        };
        let lines = CpuLines::measured(8, 8, &sampled(point, 60e-6)).unwrap();
        assert_eq!(lines.expert.row, RowCost::AtMost(Nanoseconds::of(120e-6 / 7.).unwrap()));
        assert_eq!(lines.expert.nanoseconds(8.), lines.expert.one.get() + 7. * lines.expert.row.bound().get());
        // 25 µs a row over 7 rows, 175 µs, past a 2 µs resolution.
        let sloped = |experts: usize, rows: usize| point(experts, 1).max(1e-6) + rows.saturating_sub(1) as f64 * 25e-6 * (experts.min(1) as f64);
        let lines = CpuLines::measured(8, 8, &sampled(sloped, 2e-6)).unwrap();
        assert_eq!(lines.expert.row, RowCost::Measured(Nanoseconds(25_000)));
    }

    /// Build discrete `ExpertLines` for a 3 MB expert given link bandwidth (`b_link_gbs`),
    /// uncontended HostRam bandwidth (`b_mem_gbs`, `None` for zero-cost uncontended bus),
    /// measured concurrent `DMA ∥ CPU` aggregate bandwidth (`b_joint_gbs`), and
    /// uncontended CPU-site time (`cpu_ns`).
    fn topology_lines(
        b_link_gbs: f64,
        b_mem_gbs: Option<f64>,
        b_joint_gbs: Option<f64>,
        cpu_ns: u32,
    ) -> ExpertLines {
        const RECORD: u64 = 3_000_000;
        let ns_of_gbs = |gbs: f64| Nanoseconds::of(RECORD as f64 / (gbs * 1e9)).unwrap();
        let ns = |v: u32| Nanoseconds::try_from(v).unwrap();
        let link = PassLine { weights: ns(ns_of_gbs(b_link_gbs).0 + 5_000), row: ns(100) };
        let resident = PassLine { weights: ns(5_000), row: ns(100) };
        let memory = b_mem_gbs.map_or(ns(0), ns_of_gbs);
        let joint = b_joint_gbs.map_or(memory, ns_of_gbs).max(memory);
        ExpertLines {
            host: HostLines::discrete(
                DiscreteHost::new(
                    CpuOffload::Enabled(CpuLines {
                        expert: RowLine { one: ns(cpu_ns), row: RowCost::Measured(ns(1_000)) },
                        handshake: ns(4_000),
                    }),
                    memory,
                    joint,
                    link.weights,
                    ZERO_FILE_LINE,
                )
                .unwrap(),
                NonZeroU64::new(RECORD).unwrap(),
            ),
            gpu: GpuLines::new(link, resident),
        }
    }

    /// 1. Gen5 + 2-ch DDR5 (`B_link = 43.6 GB/s`, `B_mem = 47.8 GB/s`,
    ///    contended `B_joint <= 47.8 GB/s`): CPU-site is naturally suppressed
    ///    (0 CPU experts assigned), both under measured contention (`B_joint <= B_link`)
    ///    and under the analytical upper bound (`B_joint = B_mem = 47.8 GB/s`).
    #[test]
    fn gen5_dual_channel_ddr5_suppresses_cpu_site() {
        let layout = PolicyLayout { words: 11, cpu: 0, cpu_row: 1, handshake: 2, link: 3, link_contended: 9, link_row: 4, link_busy: 8, hit: 5, hit_row: 6, priced: 7 };
        let words = |lines: &ExpertLines| {
            lines
                .policy(&layout, SiteLines::Measured(lines.host.as_discrete().unwrap().cpu.as_lines().unwrap()))
                .into_iter()
                .collect::<std::collections::BTreeMap<_, _>>()
        };

        let contended = topology_lines(43.6, Some(47.8), Some(42.0), 75_000);
        assert_eq!(contended.effective_cpu(), None);
        let served = contended.serve(Pass::Decode, &hits(2.), &misses(8, 1.));
        assert_eq!(served.at(Site::Cpu), 0, "{served:?}");
        assert_eq!(served.at(Site::Link), 8, "{served:?}");
        let pol = words(&contended);
        assert_eq!(pol[&layout.priced], 0, "POLICY_PRICED must be cleared when CPU-site has zero headroom");
        assert!(!pol.contains_key(&layout.cpu));

        let analytical = topology_lines(43.6, Some(47.8), None, 75_000);
        let eff = analytical.effective_cpu().expect("positive spare headroom prices t_spare");
        assert!(eff.expert.one.get() > 700_000., "expected ~714 us residual bus cost, got {}", eff.expert.one.get());
        let served = analytical.serve(Pass::Decode, &hits(2.), &misses(8, 1.));
        assert_eq!(served.at(Site::Cpu), 0, "{served:?}");
        assert_eq!(served.at(Site::Link), 8, "{served:?}");
    }

    /// 2. Gen4 + 2-ch DDR5 (`B_link = 20 GB/s`, `B_mem = 47.8 GB/s`,
    ///    contended `B_joint = 44 GB/s`): CPU-site is naturally enabled and
    ///    receives the headroom-bounded share of misses (`B_spare = 24 GB/s` ->
    ///    `t_spare = 125 µs`), strictly less than uncontended `75 µs`.
    #[test]
    fn gen4_dual_channel_ddr5_bounds_cpu_to_spare_headroom() {
        let contended = topology_lines(20.0, Some(47.8), Some(44.0), 75_000);
        let uncontended = topology_lines(20.0, None, None, 75_000);

        let eff = contended.effective_cpu().expect("Gen4 + DDR5 has spare HostRam headroom");
        assert!(
            (eff.expert.one.get() - 125_000.).abs() < 200.,
            "expected ~125 µs for 24 GB/s spare headroom, got {}",
            eff.expert.one.get()
        );

        let served = contended.serve(Pass::Decode, &hits(3.), &misses(8, 1.));
        let served_uncontended = uncontended.serve(Pass::Decode, &hits(3.), &misses(8, 1.));
        assert_eq!(served.at(Site::Cpu), 5, "headroom-bounded CPU share with link = dma + resident: {served:?}");
        assert_eq!(served.at(Site::Link), 3, "{served:?}");
        assert!(
            served.at(Site::Cpu) < served_uncontended.at(Site::Cpu),
            "contended CPU share ({}) must be strictly below uncontended ({})",
            served.at(Site::Cpu),
            served_uncontended.at(Site::Cpu),
        );
    }

    /// 3. Gen5 + 8-ch EPYC DDR5 (`B_link = 43.6 GB/s`, `B_mem = 300 GB/s`):
    ///    spare headroom (`~256 GB/s`, `t_spare ≈ 11.7 µs`) far exceeds CPU-site
    ///    rate (`75 µs`), so CPU-site runs at its full uncontended rate in parallel.
    #[test]
    fn gen5_eight_channel_epyc_runs_cpu_uncontended() {
        let epyc = topology_lines(43.6, Some(300.0), Some(295.0), 75_000);
        let uncontended = topology_lines(43.6, None, None, 75_000);

        assert_eq!(epyc.effective_cpu(), epyc.host.as_discrete().unwrap().cpu.lines(), "EPYC spare headroom must not throttle CPU-site");
        let served = epyc.serve(Pass::Decode, &hits(2.), &misses(8, 1.));
        let served_uncontended = uncontended.serve(Pass::Decode, &hits(2.), &misses(8, 1.));
        assert_eq!(served.sites, served_uncontended.sites);
        assert!(served.at(Site::Cpu) >= 3, "CPU should run in parallel with Gen5 DMA on EPYC: {served:?}");
    }

    /// 4. Unified memory (Apple Silicon / GB10): `HostTier::Unified` cannot hold
    ///    a discrete CPU offload site or discrete bus contention by construction.
    #[test]
    fn unified_memory_has_no_shared_link_contention() {
        let ns = |v: u32| Nanoseconds::try_from(v).unwrap();
        let unified = ExpertLines {
            host: HostLines::unified(ZERO_RECORD_LINE, NonZeroU64::new(3_000_000).unwrap()),
            gpu: GpuLines::unified(PassLine { weights: ns(5_000), row: ns(100) }),
        };
        assert!(unified.host.as_discrete().is_none());
        assert_eq!(unified.effective_cpu(), None);
        assert_eq!(unified.contended_link_line(), unified.gpu.link);
    }

    /// 5. `DiscreteHost::new` rejects inverted contention (`joint_memory < memory`)
    ///    and serializes/deserializes cleanly without optional fields.
    #[test]
    fn discrete_host_rejects_inverted_contention_and_roundtrips() {
        let ns = |v: u32| Nanoseconds::try_from(v).unwrap();
        assert_eq!(
            DiscreteHost::new(CpuOffload::Disabled, ns(38_000), ns(30_000), ns(86_000), ZERO_FILE_LINE),
            Err(HostTopologyError::JointFasterThanUncontended { memory_ns: 38_000, joint_ns: 30_000 })
        );
        let host = HostLines::discrete(
            DiscreteHost::uncontended(CpuOffload::Disabled, ns(38_000), ns(86_000), ZERO_FILE_LINE),
            NonZeroU64::new(1_930_000).unwrap(),
        );
        let json = serde_json::to_string(&host).unwrap();
        let back: HostLines = serde_json::from_str(&json).unwrap();
        assert_eq!(back, host);
    }

    /// 6. Pure DMA transfer time (`gpu.link.weights - gpu.resident.weights`) is
    ///    used for `HostRam` bus contention.
    #[test]
    fn effective_cpu_compares_against_pure_dma_excluding_resident_compute() {
        let gen5_54d009 = topology_lines(43.57, Some(47.83), Some(47.83), 180_000);
        assert!(gen5_54d009.effective_cpu().unwrap().expert.one.get() > 700_000.);
        assert_eq!(gen5_54d009.serve(Pass::Decode, &hits(2.), &misses(8, 1.)).at(Site::Cpu), 0);

        let gen5_slow_cpu = topology_lines(49.06, Some(54.0), Some(52.0), 2_000_000);
        assert!(gen5_slow_cpu.effective_cpu().unwrap().expert.one.get() >= 2_000_000.);
        assert_eq!(gen5_slow_cpu.serve(Pass::Decode, &hits(2.), &misses(20, 1.)).at(Site::Cpu), 0);

        let gen5 = topology_lines(43.57, Some(47.8), Some(43.0), 75_000);
        assert_eq!(gen5.effective_cpu(), None);

        let gen4_3090 = topology_lines(19.31, Some(47.8), Some(36.90), 261_000);
        assert!(gen4_3090.effective_cpu().is_some(), "Gen4 3090 (B_joint 36.9 >> B_dma 19.31) must keep CPU-site enabled");
    }

    /// 7. Runtime `passed()` updates inflating `gpu.link.weights` must never
    ///    shrink `effective_cpu_for`'s effective per-expert time or flip a
    ///    suppressed CPU site to enabled (positive-feedback loop guard).
    #[test]
    fn passed_never_shrinks_effective_cpu_or_enables_suppressed_site() {
        let ns = |v: u32| Nanoseconds::try_from(v).unwrap();
        let make_host = |t_dma_ns: u32, t_joint_ns: u32, cpu_ns: u32| {
            let link = PassLine { weights: ns(t_dma_ns + 5_000), row: ns(100) };
            let resident = PassLine { weights: ns(5_000), row: ns(100) };
            ExpertLines {
                host: HostLines::discrete(
                    DiscreteHost::uncontended(
                        CpuOffload::Enabled(CpuLines {
                            expert: RowLine { one: ns(cpu_ns), row: RowCost::Measured(ns(1_000)) },
                            handshake: ns(4_000),
                        }),
                        ns(t_joint_ns),
                        link.weights,
                        ZERO_FILE_LINE,
                    ),
                    NonZeroU64::new(3_000_000).unwrap(),
                ),
                gpu: GpuLines::new(link, resident),
            }
        };

        let high = make_host(100_000, 50_000, 40_000);
        let cpu = high.host.as_discrete().unwrap().cpu.lines().unwrap();
        let before = high.effective_cpu_for(cpu).expect("50% headroom enables CPU-site");
        assert_eq!(before.expert.one, ns(100_000));

        let contended_once = high.passed([10e-6, 5e-6, 220e-6, 50e-6]);
        let after_once = contended_once.effective_cpu_for(cpu).expect("still enabled");
        assert_eq!(after_once.expert.one, before.expert.one, "passed() must not shrink t_spare");

        let contended_twice = contended_once.passed([10e-6, 5e-6, 400e-6, 50e-6]);
        let after_twice = contended_twice.effective_cpu_for(cpu).expect("still enabled");
        assert_eq!(after_twice.expert.one, before.expert.one, "repeated passed() must preserve load-time baseline_dma");

        let ddr4 = make_host(50_000, 44_000, 40_000);
        let ddr4_cpu = ddr4.host.as_discrete().unwrap().cpu.lines().unwrap();
        let ddr4_before = ddr4.effective_cpu_for(ddr4_cpu).expect("positive spare headroom prices t_spare");
        assert_eq!(ddr4_before.expert.one, ns(366_667));
        let ddr4_passed = ddr4.passed([10e-6, 5e-6, 115e-6, 50e-6]);
        let ddr4_after = ddr4_passed.effective_cpu_for(ddr4_cpu).expect("still priced at load-time t_spare");
        assert_eq!(
            ddr4_after.expert.one,
            ddr4_before.expert.one,
            "passed() inflating gpu.link.weights must never shrink t_spare"
        );
    }

    /// 8. Narrow spare headroom (`t_joint / t_dma = 0.88`) prices `t_spare`
    ///    into `effective_one` so narrow bursts stay GPU-only, zero spare
    ///    bandwidth (`t_joint == t_dma`) suppresses `Site::Cpu`, and high
    ///    headroom (`t_joint / t_dma = 0.50`) splits multi-miss bursts.
    #[test]
    fn ddr4_narrow_headroom_suppresses_cpu_site_while_high_headroom_keeps_it_enabled() {
        let ns = |v: u32| Nanoseconds::try_from(v).unwrap();
        let layout = PolicyLayout { words: 11, cpu: 0, cpu_row: 1, handshake: 2, link: 3, link_contended: 9, link_row: 4, link_busy: 8, hit: 5, hit_row: 6, priced: 7 };
        let make = |t_dma_ns: u32, t_joint_ns: u32| {
            let link = PassLine { weights: ns(t_dma_ns + 5_000), row: ns(100) };
            let resident = PassLine { weights: ns(5_000), row: ns(100) };
            ExpertLines {
                host: HostLines::discrete(
                    DiscreteHost::uncontended(
                        CpuOffload::Enabled(CpuLines {
                            expert: RowLine { one: ns(40_000), row: RowCost::Measured(ns(1_000)) },
                            handshake: ns(4_000),
                        }),
                        ns(t_joint_ns),
                        link.weights,
                        ZERO_FILE_LINE,
                    ),
                    NonZeroU64::new(3_000_000).unwrap(),
                ),
                gpu: GpuLines::new(link, resident),
            }
        };

        let ddr4 = make(50_000, 44_000);
        assert_eq!(ddr4.effective_cpu().unwrap().expert.one, ns(366_667));
        let served = ddr4.serve(Pass::Decode, &hits(2.), &misses(6, 1.));
        assert_eq!(served.at(Site::Cpu), 0, "{served:?}");
        assert_eq!(served.at(Site::Link), 6, "{served:?}");

        let boundary = make(50_000, 50_000);
        assert_eq!(boundary.effective_cpu(), None);
        let pol: std::collections::BTreeMap<_, _> = boundary
            .policy(&layout, SiteLines::Measured(boundary.host.as_discrete().unwrap().cpu.as_lines().unwrap()))
            .into_iter()
            .collect();
        assert_eq!(pol[&layout.priced], 0);

        let high = make(100_000, 50_000);
        let eff = high.effective_cpu().expect("50% headroom must keep CPU-site enabled");
        assert_eq!(eff.expert.one, ns(100_000));
        let high_served = high.serve(Pass::Decode, &hits(2.), &misses(8, 1.));
        assert!(high_served.at(Site::Cpu) > 0, "high-headroom host should assign misses to CPU: {high_served:?}");
    }

    /// 9. Contended DMA rate physics: offloading C of N experts to CPU-site
    ///    is chosen iff `max((N - C) * t_dma_contended, fixed + C * t_cpu) < N * t_dma_uncontended`.
    #[test]
    fn contended_dma_rate_governs_cpu_offload_split() {
        let ns = |v: u32| Nanoseconds::try_from(v).unwrap();
        let make = |link_ns: u32, contended_ns: u32, cpu_ns: u32, handshake_ns: u32| {
            let link = PassLine { weights: ns(link_ns), row: ns(0) };
            let resident = PassLine { weights: ns(0), row: ns(0) };
            ExpertLines {
                host: HostLines::discrete(
                    DiscreteHost::new(
                        CpuOffload::Enabled(CpuLines {
                            expert: RowLine { one: ns(cpu_ns), row: RowCost::Measured(ns(0)) },
                            handshake: ns(handshake_ns),
                        }),
                        ns(0),
                        ns(0),
                        ns(contended_ns),
                        ZERO_FILE_LINE,
                    )
                    .unwrap(),
                    NonZeroU64::new(3_000_000).unwrap(),
                ),
                gpu: GpuLines::new(link, resident),
            }
        };

        let slow_split = make(100_000, 180_000, 180_000, 20_000);
        let served = slow_split.serve(Pass::Decode, &[], &misses(3, 1.));
        assert_eq!((served.at(Site::Cpu), served.at(Site::Link)), (0, 3), "{served:?}");
        assert!((served.end_seconds - 300e-6).abs() < 1e-12, "{served:?}");

        let exact_tie = make(100_000, 160_000, 250_000, 50_000);
        let served = exact_tie.serve(Pass::Decode, &[], &misses(8, 1.));
        assert_eq!((served.at(Site::Cpu), served.at(Site::Link)), (0, 8), "{served:?}");
        assert!((served.end_seconds - 800e-6).abs() < 1e-12, "{served:?}");

        let fast_split = make(100_000, 120_000, 150_000, 10_000);
        let served = fast_split.serve(Pass::Decode, &[], &misses(8, 1.));
        assert_eq!((served.at(Site::Cpu), served.at(Site::Link)), (3, 5), "{served:?}");
        assert!((served.end_seconds - 600e-6).abs() < 1e-12, "{served:?}");

        let all_cpu = make(100_000, 500_000, 40_000, 10_000);
        let served = all_cpu.serve(Pass::Decode, &[], &misses(1, 1.));
        assert_eq!((served.at(Site::Cpu), served.at(Site::Link)), (1, 0), "{served:?}");
        assert!((served.end_seconds - 50e-6).abs() < 1e-12, "{served:?}");

        let zero_cont = make(100_000, 100_000, 150_000, 10_000);
        assert_eq!(zero_cont.contended_link_line(), zero_cont.gpu.link);
    }

    /// 10. Bandwidth conservation when `contended_link` and `joint_memory` are both
    ///     measured: `1 / t_dma_contended + 1 / t_cpu_bus = 1 / t_joint` (no double-counting).
    #[test]
    fn effective_cpu_with_contended_link_conserves_joint_bandwidth() {
        let ns = |v: u32| Nanoseconds::try_from(v).unwrap();
        const RECORD: f64 = 3_000_000.0;
        let t_dma = (RECORD / 20e9 * 1e9).round() as u32;
        let t_dma_cont = (RECORD / 14e9 * 1e9).round() as u32;
        let t_joint = (RECORD / 32e9 * 1e9).round() as u32;
        let resident_ns = 5_000u32;
        let link = PassLine { weights: ns(t_dma + resident_ns), row: ns(100) };
        let resident = PassLine { weights: ns(resident_ns), row: ns(100) };
        let lines = ExpertLines {
            host: HostLines::discrete(
                DiscreteHost::new(
                    CpuOffload::Enabled(CpuLines {
                        expert: RowLine { one: ns(120_000), row: RowCost::Measured(ns(1_000)) },
                        handshake: ns(4_000),
                    }),
                    ns(60_000),
                    ns(t_joint),
                    ns(t_dma_cont + resident_ns),
                    ZERO_FILE_LINE,
                )
                .unwrap(),
                NonZeroU64::new(RECORD as u64).unwrap(),
            ),
            gpu: GpuLines::new(link, resident),
        };
        let eff = lines.effective_cpu().expect("B_joint=32 > B_dma=20 keeps CPU enabled");
        let expected_cpu_bus = RECORD / 18e9 * 1e9;
        assert!(
            (eff.expert.one.get() - expected_cpu_bus).abs() < 200.,
            "expected t_cpu_bus ≈ {expected_cpu_bus} ns (18 GB/s), got {}",
            eff.expert.one.get()
        );
    }

    /// 11. `GpuLines` round-trips cleanly with mandatory `baseline_dma`.
    #[test]
    fn gpu_lines_roundtrips_with_mandatory_baseline_dma() {
        let gpu = GpuLines::new(
            PassLine { weights: Nanoseconds(86_000), row: Nanoseconds(100) },
            PassLine { weights: Nanoseconds(5_000), row: Nanoseconds(100) },
        );
        assert_eq!(gpu.baseline_dma, Nanoseconds(81_000));
        let json = serde_json::to_string(&gpu).unwrap();
        let back: GpuLines = serde_json::from_str(&json).unwrap();
        assert_eq!(back, gpu);
    }

    /// RTX 5090 Gen5. An idle link wins these bursts. While prior moves
    /// occupy it, CPU service can complete before the next transfer starts.
    #[test]
    fn exact_site_gen5_checks_backlog_and_contended_headroom() {
        let ns = |v: u32| Nanoseconds::try_from(v).unwrap();
        let make = |t_joint_ns: u32| {
            let link = PassLine { weights: ns(30_734), row: ns(100) };
            let resident = PassLine { weights: ns(2_700), row: ns(100) };
            let mut gpu = GpuLines::new(link, resident);
            gpu.moves = Moves { link: ns(200_000), records: 1. };
            ExpertLines {
                host: HostLines::discrete(
                    DiscreteHost::new(
                        CpuOffload::Enabled(CpuLines {
                            expert: RowLine { one: ns(89_543), row: RowCost::Measured(ns(1_000)) },
                            handshake: ns(4_000),
                        }),
                        ns(t_joint_ns),
                        ns(t_joint_ns),
                        ns(60_973),
                        ZERO_FILE_LINE,
                    )
                    .unwrap(),
                    NonZeroU64::new(1_350_000).unwrap(),
                ),
                gpu,
            }
        };

        for joint in [26_000, 29_000] {
            let busy = make(joint);
            let idle = ExpertLines { gpu: GpuLines { moves: Moves::NONE, ..busy.gpu }, ..busy };
            assert_eq!(busy.effective_cpu().unwrap().expert.one, ns(89_543));
            for count in [1, 2] {
                let batch = misses(count, 1.);
                assert_eq!(idle.serve(Pass::Decode, &hits(2.), &batch).at(Site::Cpu), 0);
                assert_eq!(busy.serve(Pass::Decode, &hits(2.), &batch).at(Site::Cpu), count);
            }
        }
        let full = make(60_973 - 2_700);
        assert_eq!(make(60_973 - 2_701).effective_cpu(), None);
        assert_eq!(full.effective_cpu(), None);
        assert_eq!(full.serve(Pass::Decode, &hits(2.), &misses(2, 1.)).at(Site::Cpu), 0);
    }

    /// 13. Dual-channel DDR4 Gen4 host (`B_dma = 19.9 GB/s`, `B_dma_cont = 14 GB/s`,
    ///     `B_joint = 26 GB/s`, `B_dma < B_joint < 1.5 * B_dma`).
    #[test]
    fn ddr4_dual_channel_contended_link_admits_cpu_for_wide_verify_burst() {
        let ns = |v: u32| Nanoseconds::try_from(v).unwrap();
        const RECORD: f64 = 10_356_000.0;
        let t_dma = (RECORD / 19.9e9 * 1e9).round() as u32;
        let t_dma_cont = (RECORD / 14.0e9 * 1e9).round() as u32;
        let t_joint = (RECORD / 26.0e9 * 1e9).round() as u32;
        let resident_ns = 12_000u32;
        let link = PassLine { weights: ns(t_dma + resident_ns), row: ns(200) };
        let resident = PassLine { weights: ns(resident_ns), row: ns(200) };
        let lines = ExpertLines {
            host: HostLines::discrete(
                DiscreteHost::new(
                    CpuOffload::Enabled(CpuLines {
                        expert: RowLine { one: ns(450_000), row: RowCost::Measured(ns(5_000)) },
                        handshake: ns(10_000),
                    }),
                    ns((RECORD / 32.0e9 * 1e9).round() as u32),
                    ns(t_joint),
                    ns(t_dma_cont + resident_ns),
                    ZERO_FILE_LINE,
                )
                .unwrap(),
                NonZeroU64::new(RECORD as u64).unwrap(),
            ),
            gpu: GpuLines::new(link, resident),
        };
        assert!(lines.effective_cpu().is_some(), "aggregate B_joint=26 > B_dma=19.9 must keep CPU enabled");
        let single = lines.serve(Pass::Decode, &[], &misses(1, 1.));
        assert_eq!(single.at(Site::Cpu), 0, "single miss N=1 stays GPU-only: {single:?}");
        let wide = lines.serve(Pass::Decode, &[], &misses(20, 1.));
        assert!(wide.at(Site::Cpu) > 0, "wide verify burst N=20 must split DMA||CPU: {wide:?}");
        let gpu_only_s = 20.0 * f64::from(t_dma + resident_ns) * 1e-9;
        assert!(wide.end_seconds < gpu_only_s, "split makespan {} must beat GPU-only {gpu_only_s}", wide.end_seconds);

        let make_at = |handshake_ns: u32, contended_link: Nanoseconds| {
            let link = PassLine { weights: ns(110_000), row: ns(200) };
            let resident = PassLine { weights: ns(10_000), row: ns(200) };
            ExpertLines {
                host: HostLines::discrete(
                    DiscreteHost::new(
                        CpuOffload::Enabled(CpuLines {
                            expert: RowLine { one: ns(200_000), row: RowCost::Measured(ns(2_000)) },
                            handshake: ns(handshake_ns),
                        }),
                        ns(83_333),
                        ns(83_333),
                        contended_link,
                        ZERO_FILE_LINE,
                    )
                    .unwrap(),
                    NonZeroU64::new(RECORD as u64).unwrap(),
                ),
                gpu: GpuLines::new(link, resident),
            }
        };
        let unmeasured_0 = make_at(0, ns(110_000));
        let unmeasured_110 = make_at(110_000, ns(110_000));
        let spare_0 = unmeasured_0.effective_cpu().unwrap().expert.one;
        assert_eq!(spare_0, unmeasured_110.effective_cpu().unwrap().expert.one);
        assert!((spare_0.get() - 500_000.).abs() < 20., "expected ~500 us, got {}", spare_0.get());
        assert!(
            unmeasured_110.serve(Pass::Decode, &[], &misses(8, 1.)).at(Site::Cpu)
                <= unmeasured_0.serve(Pass::Decode, &[], &misses(8, 1.)).at(Site::Cpu)
        );

        let make_cpu = |cpu_one_ns: u32| {
            let link = PassLine { weights: ns(110_000), row: ns(200) };
            let resident = PassLine { weights: ns(10_000), row: ns(200) };
            ExpertLines {
                host: HostLines::discrete(
                    DiscreteHost::uncontended(
                        CpuOffload::Enabled(CpuLines {
                            expert: RowLine { one: ns(cpu_one_ns), row: RowCost::Measured(ns(1_000)) },
                            handshake: ns(0),
                        }),
                        ns(60_000),
                        link.weights,
                        ZERO_FILE_LINE,
                    ),
                    NonZeroU64::new(RECORD as u64).unwrap(),
                ),
                gpu: GpuLines::new(link, resident),
            }
        };
        let cpu_40 = make_cpu(40_000);
        let cpu_60 = make_cpu(60_000);
        let cpu_200 = make_cpu(200_000);
        assert_eq!(cpu_40.effective_cpu().unwrap().expert.one, ns(150_000));
        assert_eq!(cpu_60.effective_cpu().unwrap().expert.one, ns(150_000));
        assert_eq!(cpu_200.effective_cpu().unwrap().expert.one, ns(200_000));
        let burst_40 = cpu_40.serve(Pass::Decode, &[], &misses(8, 1.));
        let burst_60 = cpu_60.serve(Pass::Decode, &[], &misses(8, 1.));
        let burst_200 = cpu_200.serve(Pass::Decode, &[], &misses(8, 1.));
        assert_eq!(burst_40.at(Site::Cpu), burst_60.at(Site::Cpu), "40 us vs 60 us below 150 us bus floor must match");
        assert!(burst_40.at(Site::Cpu) > 0, "8-miss burst at 150 us effective CPU vs 110 us link should split");
        assert!(
            burst_200.at(Site::Cpu) <= burst_60.at(Site::Cpu),
            "slower CPU (200 us > 60 us) must never widen CPU split: {} > {}",
            burst_200.at(Site::Cpu),
            burst_60.at(Site::Cpu),
        );

        let low_hs = make_at(0, ns(130_000));
        let mid_hs = make_at(110_000, ns(130_000));
        let high_hs = make_at(2_000_000, ns(130_000));
        assert_eq!(low_hs.serve(Pass::Decode, &[], &misses(1, 1.)).at(Site::Cpu), 0);
        assert_eq!(mid_hs.serve(Pass::Decode, &[], &misses(1, 1.)).at(Site::Cpu), 0);
        assert_eq!(high_hs.serve(Pass::Decode, &[], &misses(1, 1.)).at(Site::Cpu), 0);
        let wide_low = low_hs.serve(Pass::Decode, &[], &misses(20, 1.));
        let wide_mid = mid_hs.serve(Pass::Decode, &[], &misses(20, 1.));
        let wide_high = high_hs.serve(Pass::Decode, &[], &misses(20, 1.));
        assert!(wide_low.at(Site::Cpu) > 0, "profitable wide burst at handshake=0 must split: {wide_low:?}");
        assert!(
            wide_mid.at(Site::Cpu) <= wide_low.at(Site::Cpu),
            "raising handshake 0 -> 110 us must not widen CPU split: {} > {}",
            wide_mid.at(Site::Cpu),
            wide_low.at(Site::Cpu),
        );
        assert_eq!(
            wide_high.at(Site::Cpu),
            0,
            "prohibitive handshake must eliminate CPU split on identical bandwidth lines"
        );
    }
}
