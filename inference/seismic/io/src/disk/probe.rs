//! # A volume's curve
//!
//! How fast a device reads depends on the bytes it holds in flight and on
//! the size of the reads that hold them, and how soon it serves a lone
//! request on how the request is split; no two devices measured agree
//! (`magnitude-artifacts`' `tests/read_depth`, uncached reads at random
//! offsets of Qwen3.6 35B's file):
//!
//! - GB10's NVMe: the rate is the bytes in flight's alone, 8 MiB reaching
//!   10.1–10.2 GB/s in reads of 128 KiB to 2 MiB and 2 MiB only 4.5–5.2; a
//!   1.9 MB record alone reads in 0.41 ms as one read, 0.65 ms as fifteen
//!   128 KiB reads at once.
//! - an RTX 3090 host (Xeon E5-2696 v3): 2 MiB in flight reads 2.84 GB/s in
//!   128 KiB reads and 3.47 in 512 KiB ones, and 128 KiB reads near the
//!   device's 3.6 only at 16 MiB; yet a record alone reads in 1.9 ms as
//!   fifteen 128 KiB reads, 3.8 ms as one.
//! - Mac internal drives: the rate tracks the reads in flight more than
//!   their bytes. An M4 Max reads stacked ranges at 6.48 GB/s 16 deep and
//!   6.73 32 deep, 256 KiB reads at 5.86 16 deep; an M4 Pro's stacked ranges
//!   rise from 4.21 GB/s 2 deep to 5.13 4 deep and are flat after.
//!
//! So only a volume can say how it is read best, and it is probed
//! ([`VolumeLines`]): a file of the volume is read uncached, its cached
//! pages dropped first, at each read size its request needs and every
//! window doubling from one read to [`WIDEST_WINDOW`], from as many threads
//! as hold the window, for [`PROBE_SECONDS`], in [`PASSES`] passes in
//! alternating order; each point is the median of its passes, with their
//! half range as its spread. One pass's points differ by up to 30% at the
//! knee and a few percent past it, so a decision from one pass flipped
//! between processes (GB10: 8 MiB in 1 MiB reads, then 16 MiB in 2 MiB).
//! Each volume is probed under its own lock, so one volume's probe holds no
//! other's reader.
//!
//! A step's request ([`Urgent`]) is the most one step's request reads,
//! `records` records of the model file each stored as separate ranges
//! (`parts`). Its read sizes run from [`LEAST_READ`] doubling to the least
//! that holds a record's widest range, at most [`WIDEST_WINDOW`], past
//! which no window holds a read; and its lone record is timed at each:
//! submitted to the read engine due in pieces of that size, as a step's own
//! reads are, so what it pays is the engine's (its cut, wakes and copies),
//! which threads reading the same sizes do not show (GB10, 200 lone experts
//! of three ranges each: 0.63–0.73 ms by threads at any size, 0.70–0.96
//! through the engine, 128 KiB the slowest). A reader no step waits on (a
//! load's import: no [`Urgent`]) probes [`LEAST_READ`] alone.
//!
//! The probe keeps the whole curve ([`Curve`]): every point it measured, with
//! its noise, and each lone time. Nothing is collapsed where it is measured;
//! the link's depths and read sizes ([`Shape`]) are derived from it where
//! they are used, by these rules (every "within the noise" is of the two
//! points' spreads, or a median's standard error):
//!
//! - **The knee** of a line: the narrowest window whose rate is within the
//!   noise of its best rate. M4 Max stacked ranges: 16 to 32 deep, by the
//!   noise; M4 Pro: 4 deep; GB10 above any decode depth.
//! - **The knee depth**: the most in flight, parked and read ahead, beside
//!   which a read ahead may start. A request's is set by its **range
//!   line**: its own ranges, each one piece, read ahead through the
//!   engine's queue with more queued than its link admits, the link's knee
//!   that many ranges, at every depth to 8 ranges and a quarter more each
//!   past it, to the first depth within the noise of the one before: the
//!   reads it prices, read as they are. A line held instead by a thread a
//!   range, each waiting for its own read before the next, paid a wake a
//!   read and read an M4 Pro's drive 3–4% short of the engine's queue
//!   (4.07–4.17 GB/s 3–4 deep against 4.31–4.34, `tests/read_path.rs`),
//!   placing its knee a range deep. A range holds its piece in flight, its
//!   bytes as the aligned read that serves it at any offset
//!   ([`Urgent::span`]), so a knee of `k` ranges admits `k`. Its knee is the
//!   fewest ranges whose transfers at the line's best rate cover one
//!   range's latency, `⌈D/R₁⌉` (`latency_knee`): fewer leave the drive a
//!   gap between reads, and each one more adds no rate and delays a parked
//!   read arriving behind them by a range's transfer (an M4 Pro's internal
//!   drive: about 0.12 ms for each 640 KB range more). The knee of the
//!   line's noise placed it a range past that (cecff5's 3900 KiB, where
//!   simulating its two-row cell at 2600 gained 2 ms a token). A knee of
//!   other reads misplaces it: an M4 Pro's 1 MiB reads put it at 4 MiB
//!   where its 580–710 KiB ranges reach their rate 4 deep, about 2.6 MB;
//!   and threads reading those ranges reach 5.1 GB/s where the engine reads
//!   a prompt's experts at 3.86, so only the engine's own reads say what
//!   its reads ahead are served at. Its reads ahead are cut at the least
//!   read size holding its widest range, so each is one piece, as the line
//!   read them. A reader no step waits on reads ahead to its line's knee
//!   (below).
//! - **The size read ahead** with no request: of the sizes that reach the
//!   volume's best rate, the one whose knee holds the fewest bytes, the
//!   wider of two that tie (fewer pieces, the same depth); its knee is the
//!   knee depth.
//! - **The size read due:** the one a lone request, the step's whole
//!   request ([`Urgent`]), is served soonest at through the engine, its
//!   least median: a park waits for every piece of its request, not for its
//!   first. Sizes within each other's noise
//!   cost it the same, so no tie rule picks among them: one that took the
//!   least such size by threads' timing chose 128 KiB demand reads on Mac
//!   Metal, slower than 256 KiB through the engine (capped decode +3.4%). A
//!   reader with no request reads due pieces at the size read ahead.
//! - **The due depth:** the least window holding a step's whole request,
//!   the depth its lone time was measured at, so none of its pieces waits
//!   on the host for another to end (Qwen3.6 on an M4 Pro's internal
//!   drive: its 1 MiB line peaks by 4 MiB, and a 4 MiB due depth decoded
//!   1.1% slower than 32 MiB; the read model gives +0.46 ms of the measured
//!   +0.47); at least the due size's widest window within the noise of its
//!   line's best rate, and the knee depth. Due reads only
//!   share the link with due reads, so a wider window costs nothing they
//!   would not wait for anyway, while serving lengthens each read's time in
//!   flight, so the knee measured alone falls short of the window a served
//!   prompt needs (GB10 CUDA's prompt fill beside the device's rounds:
//!   7.07 GB/s at 8 MiB, 7.50 at 32; capped 4k prefill 2160 to 2021 ms).
//!
//! A volume probed by the rule before this one keeps five figures instead
//! of its curve ([`EarlierChoice`]), which a load reads as they were while
//! the job probes the curve.
//!
//! The probe also measures the cores the reads occupy at every point, each
//! read copied out of a buffer as a piece that does not land straight is,
//! the median of its passes ([`read_cores`]): what the host keeps free for
//! the pool's workers, at the deepest the link reads at once.
//!
//! A reader measures nothing: the probe runs where nothing waits on it
//! ([`probe_volume`], the measurement job), a load adopts its curve
//! ([`adopt_volume`]), and until one exists a volume reads at
//! [`Shape::PENDING`].

use super::file::SourceFile;
use super::platform::{process_cpu_seconds, thread_cpu_seconds};
use super::volume::{EarlierChoice, Shape, VolumeReads};
#[cfg(doc)]
use super::volume::{adopt_volume, probe_volume, read_cores};
use super::ALIGNMENT;
use crate::scheduler::{self, request, AlignedRange, Ended, Want};
use crate::{Buffer, Error, Volume, ALIGNED_HEADROOM};
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

/// The least read size a volume's probe reads in, doubling up to the least
/// that holds a record's widest range, at most the widest window ("A
/// volume's curve"), below which no device measured read faster or sooner
/// (`magnitude-artifacts`' `tests/read_depth`).
pub(crate) const LEAST_READ: u64 = 128 * 1024;

/// The widest window a volume's probe holds in flight: 64 MiB so fast Gen5
/// NVMe drives probe 12–16+ ranges (~64 MiB) for large 8.66 MiB MoE experts
/// instead of capping at 10 ranges (28.9 MiB).
pub(crate) const WIDEST_WINDOW: u64 = 64 * 1024 * 1024;

/// The depth, in ranges, to which a range line is probed at every depth
/// ([`Urgent::depths`]): past every knee measured on a drive whose rate
/// tracks its reads in flight (an M4 Pro's internal drive, 3 to 4).
const EVERY_DEPTH_TO: u64 = 8;

/// Minimum window in bytes (`32 MiB`) before [`range_line`] may early-stop
/// when `depth < EVERY_DEPTH_TO`, so multi-channel NVMe saturation is
/// measured even for large multi-MiB ranges.
const MIN_RANGE_PROBE_WINDOW: u64 = 32 * 1024 * 1024;

/// Minimum fraction of peak throughput a point must reach to qualify as a
/// knee, preventing wide `spread` noise bars from collapsing `range_knee` or
/// `at_best` to `depth = 1`.
const RANGE_KNEE_FRACTION: f64 = 0.95;

/// Minimum fraction of the probed `points` lines' peak throughput that a
/// request's `ranges` line must reach; below this, the range line is treated
/// as collapsed/under-saturated and `knee` is floored to the `points` knee.
const RANGE_POINTS_MIN_FRACTION: f64 = 0.70;

/// Minimum preferred `due_read` when tie-breaking lone timings within
/// measurement noise: avoids 128–256 KiB fragmentation without collapsing
/// flat/noisy curves to `whole_range()` (e.g. 8 MiB), so multi-MB expert
/// parts still stripe across parallel reads and sustain NVMe QD.
const PREFERRED_MIN_DUE_READ: u64 = 512 * 1024;

/// The alignment grain a model file stores tensors at.
const TENSOR_GRAIN: u64 = 32;

/// The seconds a volume's probe reads at each read size and window, and
/// the passes it takes each point's median of.
const PROBE_SECONDS: f64 = 0.03;
const PASSES: usize = 3;

/// Noise-controlled sampling bounds for [`range_line`]: keep measuring passes
/// until the median's relative standard error drops to [`RANGE_REL_ERROR`],
/// bounded by [`RANGE_MAX_PASSES`] passes and [`RANGE_DEPTH_CAP`] wall time
/// per depth so startup stays fast while `range_knee` sees a low-noise curve.
const RANGE_REL_ERROR: f64 = 0.02;
const RANGE_MAX_PASSES: usize = 15;
const RANGE_DEPTH_CAP: std::time::Duration = std::time::Duration::from_millis(250);

/// The seconds a probe times lone records in, in rounds of one record at
/// each read size, so drift is shared within a round: on GB10 a record
/// alone takes 0.4–0.9 ms, so about 50 rounds of five sizes.
const LONE_SECONDS: f64 = 0.2;

/// The request a reader's steps wait on: `records` records of its file,
/// each stored as ranges of `parts` bytes (an expert's gate, up and down,
/// separate tensors), what one row's request at a step reads ("A volume's
/// curve").
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Urgent {
    pub parts: Vec<u64>,
    pub records: u64,
}

impl Urgent {
    /// The bytes it reads: every record's ranges.
    pub(crate) fn bytes(&self) -> u64 {
        self.records * self.parts.iter().sum::<u64>()
    }

    /// A range's bytes, the mean of its ranges.
    pub(crate) fn range(&self) -> u64 {
        self.parts.iter().sum::<u64>() / self.parts.len() as u64
    }

    /// The bytes one of its ranges holds in flight: its mean range read as
    /// the aligned piece that serves it at any offset, a block past its
    /// aligned length (a model file stores tensors off the alignment). A
    /// depth of `k` ranges is `k` of them, which a link admits as `k` pieces.
    pub fn span(&self) -> u64 {
        self.range().next_multiple_of(ALIGNMENT) + ALIGNMENT
    }

    /// The ranges in flight its range line is probed at: every depth to
    /// [`EVERY_DEPTH_TO`], then a quarter more each, while its widest
    /// ranges, counted at least [`LEAST_READ`] (the grain the read sizes'
    /// lines are deepest in), fit the widest window. A knee is admitted in
    /// whole ranges, so a coarser grid places it past the depth that reaches
    /// the rate: doubling put an M4 Pro's at 4 ranges, where 3 read as fast
    /// (4.07 against 4.17 GB/s through the engine) and each 580 KiB range
    /// took 576 µs against 437.
    pub fn depths(&self) -> Vec<u64> {
        let widest = self.parts.iter().copied().max().expect("a request has a range").max(LEAST_READ);
        std::iter::once(1)
            .chain(
                std::iter::successors(Some(2), |&depth| Some(if depth < EVERY_DEPTH_TO { depth + 1 } else { depth + depth / 4 }))
                    .take_while(|depth| depth.saturating_mul(widest) <= WIDEST_WINDOW),
            )
            .collect()
    }

    /// The least read size holding its widest range whole: its reads ahead
    /// are each one piece of it, as its range line read them.
    pub(crate) fn whole_range(&self) -> u64 {
        *self.reads().last().expect("a request reads at least one size")
    }

    /// The least window of a probe's grid that holds it whole, at most
    /// [`WIDEST_WINDOW`]: the due depth at which every piece it is cut
    /// into is in flight at once.
    fn whole(&self) -> u64 {
        self.bytes().max(LEAST_READ).next_power_of_two().min(WIDEST_WINDOW)
    }

    /// The read sizes it is probed at: from [`LEAST_READ`] doubling to the
    /// least that holds its widest range, past which a read reads nothing
    /// more of a record, or to [`WIDEST_WINDOW`], past which no window of
    /// the probe holds one.
    pub(crate) fn reads(&self) -> Vec<u64> {
        let widest = self.parts.iter().copied().max().expect("a request has a range").max(LEAST_READ).next_power_of_two();
        std::iter::successors(Some(LEAST_READ), |read| Some(read * 2)).take_while(|read| *read <= widest.min(WIDEST_WINDOW)).collect()
    }
}

/// The read sizes a probe for `urgent` reads ([`Urgent::reads`]; a reader
/// no step waits on, [`LEAST_READ`] alone).
fn reads_of(urgent: Option<&Urgent>) -> Vec<u64> {
    urgent.map_or(vec![LEAST_READ], Urgent::reads)
}

/// What a volume's probe for one request measured ("A volume's curve"):
/// each point of its read sizes' lines, and its lone record's time at each
/// read size and its range line (none for a reader no step waits on).
#[derive(Clone, Debug, PartialEq)]
pub struct Curve {
    pub points: Vec<Point>,
    pub lone: Vec<Lone>,
    pub ranges: Vec<Point>,
}

impl Curve {
    /// The points, as (read size, window), the read sizes of lone times,
    /// and the depths the range line a probe for `urgent` may reach, in
    /// order (it ends at its first flat depth): what a stored curve holds.
    pub fn grid(urgent: Option<&Urgent>) -> (Vec<(u64, u64)>, Vec<u64>, Vec<u64>) {
        let reads = reads_of(urgent);
        let (lone, depths) = urgent.map_or((Vec::new(), Vec::new()), |urgent| (reads.clone(), urgent.depths()));
        (grid(reads.iter().copied()), lone, depths)
    }

    /// The point of `urgent`'s range line `depth` ranges deep: its window
    /// the bytes that many ranges hold in flight ([`Urgent::span`]).
    pub fn range_point(urgent: &Urgent, depth: u64, rate: f64, spread: f64, cores: f64) -> Point {
        let span = urgent.span();
        Point { read: span, window: depth * span, rate, spread, cores }
    }
}

/// One read size and window of a volume: the median rate (bytes a second)
/// and cores of its passes, and the rates' half range, its spread.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    pub read: u64,
    pub window: u64,
    pub rate: f64,
    pub spread: f64,
    pub cores: f64,
}

impl Point {
    fn of(read: u64, window: u64, passes: &[(f64, f64)]) -> Self {
        let rates = passes.iter().map(|&(rate, _)| rate).collect::<Vec<_>>();
        let (least, most) = rates.iter().fold((f64::INFINITY, 0f64), |(least, most), &rate| (least.min(rate), most.max(rate)));
        let cores = median(&passes.iter().map(|&(_, cores)| cores).collect::<Vec<_>>());
        Self { read, window, rate: median(&rates), spread: (most - least) / 2., cores }
    }

    /// A range-line point from noise-controlled passes: median rate and cores,
    /// with the robust median standard error (`median_error`) as `spread` so a
    /// single jitter spike never inflates `spread` and under-sizes `range_knee`.
    fn of_precise(read: u64, window: u64, passes: &[(f64, f64)]) -> Self {
        let rates = passes.iter().map(|&(rate, _)| rate).collect::<Vec<_>>();
        let cores = median(&passes.iter().map(|&(_, cores)| cores).collect::<Vec<_>>());
        Self { read, window, rate: median(&rates), spread: median_error(&rates), cores }
    }
}

/// A lone request's time through the engine in pieces of `read` bytes, the
/// whole of what a step's request reads ([`Urgent`]): the median seconds of
/// its rounds and that median's standard error.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lone {
    pub read: u64,
    pub seconds: f64,
    pub error: f64,
}

/// A volume's curve as probed or adopted, and how each request reads it
/// ("A volume's curve"): each read size's line, with the bytes of the file
/// it was probed through (cached across probes of the same volume so a read
/// size is not probed twice); and what each request last adopted.
#[derive(Default)]
pub(crate) struct VolumeLines {
    lines: BTreeMap<u64, (u64, Vec<Point>)>,
    requests: HashMap<Option<Urgent>, Adopted>,
}

/// What a request last adopted: its curve (its read sizes' points as
/// probed for it, its lone times and range line), which alone sets how it
/// reads, whatever other requests of the volume adopt after it; or the rule
/// before's five figures, where only those are stored.
enum Adopted {
    Curve(Curve),
    Earlier(EarlierChoice),
}

impl VolumeLines {
    /// How `urgent` reads the volume: by the curve or earlier choice it last
    /// adopted; else at [`Shape::pending_for`] for `urgent`. Lines adopted by
    /// other requests (such as a 128 KiB bulk `loads` curve or another model's
    /// decode curve) are never reused as a fallback shape for an unprobed
    /// request.
    pub(crate) fn shape(&self, urgent: Option<&Urgent>) -> Shape {
        match self.requests.get(&urgent.cloned()) {
            Some(Adopted::Earlier(earlier)) => earlier.shape(),
            Some(Adopted::Curve(curve)) => {
                Shape::of(&curve.points, urgent.map(|urgent| Request { urgent, lone: &curve.lone, ranges: &curve.ranges }))
            }
            None => Shape::pending_for(urgent),
        }
    }

    /// Hold `curve`, probed for `urgent` through a file of `size` bytes:
    /// `urgent` reads by the curve, and its read-size lines are cached for
    /// subsequent probes of the same volume ([`Self::probe_lines`]) when
    /// probed through a file at least as large.
    pub(crate) fn adopt(&mut self, urgent: Option<&Urgent>, curve: &Curve, size: u64) {
        let mut lines = BTreeMap::<u64, Vec<Point>>::new();
        for point in &curve.points {
            lines.entry(point.read).or_default().push(*point);
        }
        for (read, points) in lines {
            if self.lines.get(&read).is_none_or(|(probed, _)| *probed <= size) {
                self.lines.insert(read, (size, points));
            }
        }
        self.requests.insert(urgent.cloned(), Adopted::Curve(curve.clone()));
    }

    /// Read `urgent` by the rule before's `choice`.
    pub(crate) fn adopt_earlier(&mut self, urgent: Option<&Urgent>, choice: EarlierChoice) {
        self.requests.insert(urgent.cloned(), Adopted::Earlier(choice));
    }

    /// Probe `urgent`'s curve through `file`: the lines it needs not yet
    /// probed through a file as large, its lone times and its range line.
    pub(crate) fn probe(&mut self, key: Volume, file: &Arc<SourceFile>, urgent: Option<&Urgent>) -> Result<Curve, Error> {
        if file.size == 0 {
            return Err(Error::Invalid("cannot probe an empty file".into()));
        }
        if let Some(urgent) = urgent {
            let widest = urgent.parts.iter().copied().max().expect("a request has a range");
            if widest > file.size {
                return Err(Error::Invalid(format!("a range of {widest} bytes beyond a file of {}", file.size)));
            }
        }
        self.probe_lines(file, &reads_of(urgent))?;
        let (lone, ranges) = match urgent {
            Some(urgent) => {
                let reads = urgent.reads();
                let seconds = lone(key, file, urgent, &reads)?;
                let lone = reads.iter().zip(&seconds).map(|(&read, seconds)| Lone { read, seconds: median(seconds), error: median_error(seconds) }).collect();
                (lone, range_line(key, file, urgent)?)
            }
            None => (Vec::new(), Vec::new()),
        };
        let points = reads_of(urgent).iter().flat_map(|read| self.lines.get(read).into_iter().flat_map(|(_, points)| points.iter().copied())).collect();
        let curve = Curve { points, lone, ranges };
        self.requests.insert(urgent.cloned(), Adopted::Curve(curve.clone()));
        Ok(curve)
    }

    /// Probe `reads`' lines not yet probed through a file as large as
    /// `file`: every window doubling from one read to [`WIDEST_WINDOW`], in
    /// [`PASSES`] passes over the points in alternating order. A line a
    /// smaller file was probed through (a draft model's, probed first) is
    /// probed again: the device's own caches may hold more of a small file
    /// than its reads would of the model's.
    fn probe_lines(&mut self, file: &SourceFile, reads: &[u64]) -> Result<(), Error> {
        let grid = grid(reads.iter().copied().filter(|read| self.lines.get(read).is_none_or(|(size, _)| *size < file.size)));
        let mut passes = vec![Vec::with_capacity(PASSES); grid.len()];
        for pass in 0..PASSES {
            for at in 0..grid.len() {
                let at = if pass % 2 == 0 { at } else { grid.len() - 1 - at };
                let (read, window) = grid[at];
                passes[at].push(rate(file, read, (window / read) as usize)?);
            }
        }
        for read in grid.iter().map(|&(read, _)| read) {
            self.lines.insert(read, (file.size, Vec::new()));
        }
        for (&(read, window), passes) in grid.iter().zip(&passes) {
            self.lines.get_mut(&read).expect("inserted above").1.push(Point::of(read, window, passes));
        }
        Ok(())
    }
}

/// A request as its probe measured it: its lone times and its range line.
pub(crate) struct Request<'a> {
    pub(crate) urgent: &'a Urgent,
    pub(crate) lone: &'a [Lone],
    pub(crate) ranges: &'a [Point],
}

impl Shape {
    /// How a volume of `points` is read ("A volume's curve"): for a
    /// request, its due pieces at the size it is read whole soonest at, at a
    /// depth holding it whole, and its reads ahead in whole ranges to its
    /// range line's knee; with none, at the size read ahead to its knee.
    pub(crate) fn of(points: &[Point], request: Option<Request>) -> Self {
        let top = *points.iter().max_by(|a, b| a.rate.total_cmp(&b.rate)).expect("a probed point");
        let at_best = |point: &Point| {
            point.rate >= RANGE_KNEE_FRACTION * top.rate
                && point.rate + point.spread + top.spread >= top.rate
        };
        let line = |read: u64| {
            let mut line = points.iter().copied().filter(|point| point.read == read).collect::<Vec<_>>();
            line.sort_by_key(|point| point.window);
            line
        };
        let mut reads = points.iter().map(|point| point.read).collect::<Vec<_>>();
        reads.sort_unstable();
        reads.dedup();
        let cores_at = |line: &[Point], window: u64| line.iter().filter(|point| point.window <= window).map(|point| point.cores).fold(0., f64::max);
        let (points_read, points_knee) = reads
            .iter()
            .filter_map(|&read| line(read).iter().find(|point| at_best(point)).map(|knee| (read, knee.window)))
            .min_by_key(|&(read, knee)| (knee, std::cmp::Reverse(read)))
            .expect("the best point reaches its own rate");
        let (ahead_read, knee, ahead_cores) = match &request {
            // The range line's measured knee, its reads ahead whole ranges;
            // cross-checked against `points` so a noisy/stalled range line can
            // never collapse `knee` below the drive's measured saturation depth.
            Some(request) => {
                let mut knee = range_knee(request.ranges);
                let ranges_top = request.ranges.iter().max_by(|a, b| a.rate.total_cmp(&b.rate)).expect("a probed range line");
                if ranges_top.rate < RANGE_POINTS_MIN_FRACTION * top.rate {
                    knee = knee.max(points_knee.next_multiple_of(request.urgent.span()));
                }
                (request.urgent.whole_range(), knee, cores_at(request.ranges, knee))
            }
            // Each size reaching the best rate, at its knee.
            None => (points_read, points_knee, cores_at(&line(points_read), points_knee)),
        };
        let due_read = request.as_ref().map_or(ahead_read, |request| {
            let best = request
                .lone
                .iter()
                .min_by(|a, b| a.seconds.total_cmp(&b.seconds))
                .expect("a request's lone times");
            let tied = request
                .lone
                .iter()
                .filter(|lone| lone.seconds <= best.seconds + best.error + lone.error)
                .map(|lone| lone.read);
            tied.clone()
                .filter(|&read| read >= PREFERRED_MIN_DUE_READ)
                .min()
                .or_else(|| tied.max())
                .expect("the best lone time is within its own error")
        });
        let due_line = line(due_read);
        let full = full_rate(&due_line);
        let due = full.window.max(knee).max(request.as_ref().map_or(0, |request| request.urgent.whole()));
        // Derive bulk-prefill (`Standing::Streamed`) byte depth directly from
        // the volume's measured curve and bulk `stream_read` piece size: bulk
        // transfers cut pieces at `stream_read >= 4 MiB` (up to 32x larger than
        // decode's `due_read`), so scaling by the volume's measured piece
        // concurrency (`<= 32` concurrent pieces, capped at `4 * WIDEST_WINDOW`)
        // keeps fast NVMe drives saturated without inflating early-plateauing
        // drives (`due < WIDEST_WINDOW / 2`) or touching decode's `due`/`knee`.
        let stream_read = ahead_read.max(4 * 1024 * 1024);
        let widest_read = *reads.last().expect("a probed read size");
        let stream_line = line(widest_read);
        let stream_knee = range_knee(&stream_line);
        let target_pieces = stream_knee
            .div_ceil(widest_read.max(LEAST_READ))
            .max((due / due_read.max(LEAST_READ)).min(32))
            .clamp(1, 32);
        let bulk_depth = if due < WIDEST_WINDOW / 2 {
            due
        } else {
            stream_read.saturating_mul(target_pieces)
        };
        let stream_due = due.max(bulk_depth).min(WIDEST_WINDOW.saturating_mul(4));
        Self {
            due,
            stream_due,
            knee,
            ahead_read,
            due_read,
            cores: cores_at(&due_line, full.window).max(ahead_cores),
        }
    }
}

/// The bytes `urgent`'s reads ahead may hold in flight, by its measured range
/// line `line`: the narrowest window on `line` whose measured rate reaches
/// within the noise of the line's best rate. Multi-channel NVMe and SSD
/// controllers scale sublinearly with queue depth (`R(k) < k · R₁`), so a
/// single-channel linear estimate `⌈D/R₁⌉` systematically under-sizes the knee
/// on fast drives (e.g. picking 3 ranges = 6.5 MiB on a Gen5 NVMe that needs
/// 10–12 ranges to saturate its 11+ GB/s bus). Using the measured knee aligns
/// request curves with the same rule [`Shape::of`] uses for unrequested lines.
fn range_knee(line: &[Point]) -> u64 {
    let top = line.iter().max_by(|a, b| a.rate.total_cmp(&b.rate)).expect("a probed range line");
    line.iter()
        .filter(|point| {
            point.rate >= RANGE_KNEE_FRACTION * top.rate
                && point.rate + point.spread + top.spread >= top.rate
        })
        .map(|point| point.window)
        .min()
        .expect("the best point reaches its own rate")
}

/// Of a line's points, the full rate's: the widest window within the noise
/// of the line's best rate ("A volume's curve": the due depth).
pub(crate) fn full_rate(line: &[Point]) -> Point {
    let top = line.iter().max_by(|a, b| a.rate.total_cmp(&b.rate)).expect("a probed point");
    *line
        .iter()
        .filter(|point| point.rate + point.spread + top.spread >= top.rate)
        .max_by_key(|point| point.window)
        .expect("the best is within its own noise")
}

/// The points a probe of read sizes `reads` reads: each size at every
/// window doubling from one read to [`WIDEST_WINDOW`].
pub(crate) fn grid(reads: impl IntoIterator<Item = u64>) -> Vec<(u64, u64)> {
    reads
        .into_iter()
        .flat_map(|read| std::iter::successors(Some(read), |window| Some(window * 2)).take_while(|window| *window <= WIDEST_WINDOW).map(move |window| (read, window)))
        .collect()
}

/// The median of `values`.
fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[sorted.len() / 2]
}

/// The standard error of `values`' median, from their interquartile range
/// (robust to a lone read's long tail, which a range is not): the spread a
/// median within it is not told apart by.
fn median_error(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let quartile = |at: usize| sorted[(at * (sorted.len() - 1)) / 4];
    // A normal's IQR is 1.349 σ, and its median's error 1.253 σ/√n.
    1.253 * (quartile(3) - quartile(1)) / 1.349 / (sorted.len() as f64).sqrt()
}

/// A random `grain`-aligned offset of `file` such that
/// `offset + length <= file.size` holds whenever `length <= file.size`.
fn random_offset(file: &SourceFile, state: &mut u64, length: u64, grain: u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state % (file.size.saturating_sub(length) / grain + 1) * grain
}

/// The bytes a second `file` reads at, and the cores its reads occupy, with
/// `depth` reads of `read` bytes in flight: `depth` threads, each reading
/// at random aligned offsets for [`PROBE_SECONDS`] from when every one has
/// started, each read into a buffer and copied out as a piece that does not
/// land straight is (the most a piece costs the host).
fn rate(file: &SourceFile, read: u64, depth: usize) -> Result<(f64, f64), Error> {
    let span = file.size.div_ceil(ALIGNMENT) * ALIGNMENT;
    let length = read.min(span) as usize;
    // Where every thread reads until, once all have started; none where one
    // could not, which ends the others at once.
    let start = (Mutex::new(None::<Option<Instant>>), Condvar::new());
    let start = &start;
    std::thread::scope(|scope| {
        let reader = |thread: u64| {
            move || -> Result<(u64, f64, Instant), Error> {
                let (mut buffer, mut sink) = (Buffer::new(length), vec![0u8; length]);
                let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ (thread + 1).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                let until = *start.1.wait_while(start.0.lock().expect("probe start"), |until| until.is_none()).expect("probe start");
                let until = until.expect("the probe started");
                let began = thread_cpu_seconds()?;
                let mut bytes = 0;
                while until.is_some_and(|until| Instant::now() < until) {
                    let at = random_offset(file, &mut state, length as u64, ALIGNMENT);
                    file.read_block(at, buffer.bytes_mut())?;
                    sink.copy_from_slice(buffer.bytes_mut());
                    bytes += (at + length as u64).min(file.size) - at;
                }
                Ok((bytes, thread_cpu_seconds()? - began, Instant::now()))
            }
        };
        let spawned = (0..depth as u64)
            .map(|thread| seismic_threads::spawn_scoped(scope, "disk-probe", reader(thread)))
            .collect::<Result<Vec<_>, _>>();
        let began = Instant::now();
        let until = spawned.as_ref().ok().map(|_| began + std::time::Duration::from_secs_f64(PROBE_SECONDS));
        *start.0.lock().expect("probe start") = Some(until);
        start.1.notify_all();
        let threads = spawned.map_err(Error::ThreadStart)?;
        let (mut bytes, mut cpu, mut ended) = (0, 0., began);
        for thread in threads {
            let (read, seconds, end) = thread.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))?;
            bytes += read;
            cpu += seconds;
            ended = ended.max(end);
        }
        let wall = (ended - began).as_secs_f64();
        Ok((bytes as f64 / wall, cpu / wall))
    })
}

/// Lone requests of `file`, each `urgent`'s whole request (its `records`
/// records, each its `parts`, each part at a random offset of its own,
/// unaligned at the 32-byte grain a model file stores tensors at, landing
/// back to back in one sink as a bank's records do): a park waits for every
/// piece of its request, so the size it is read whole soonest at is its
/// due size. Each is submitted alone to the read engine as a due request of
/// volume `key` read in pieces of each size of `reads`, as a step's own
/// reads are; in rounds of one request at each size, for [`LONE_SECONDS`]:
/// their seconds, by size and round. What a request pays is the engine's
/// (its cut into pieces, the workers it wakes, the copy of a piece that
/// does not land straight), not a read's alone.
fn lone(key: Volume, file: &Arc<SourceFile>, urgent: &Urgent, reads: &[u64]) -> Result<Vec<Vec<f64>>, Error> {
    let parts = &urgent.parts;
    // Each part gets an ALIGNMENT-aligned slot with ALIGNED_HEADROOM so lone
    // probes land zero-bounce via `AlignedRange`, matching direct staging
    // instead of biasing `due_read` down to small bounced pieces.
    let slot_bytes = |part: u64| (part as usize + ALIGNED_HEADROOM).next_multiple_of(ALIGNMENT as usize);
    let total_sink: usize = (0..urgent.records)
        .flat_map(|_| parts.iter())
        .map(|&part| slot_bytes(part))
        .sum();
    let sink: Arc<dyn crate::Destination> = Arc::new(Buffer::new(total_sink));
    // Every piece of a request at once: its due depth holds it whole. The
    // pool's workers for them are the probe's, while it runs.
    let volumes = reads
        .iter()
        .map(|&read| {
            let volume = VolumeReads { id: key, shape: Shape { due: WIDEST_WINDOW, stream_due: WIDEST_WINDOW, knee: WIDEST_WINDOW, ahead_read: read, due_read: read, cores: 0. } };
            let need = scheduler::need(&volume);
            (volume, need)
        })
        .collect::<Vec<_>>();
    let outstanding = Arc::default();
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut seconds = vec![Vec::new(); reads.len()];
    let began = Instant::now();
    while began.elapsed().as_secs_f64() < LONE_SECONDS || seconds[0].is_empty() {
        for ((volume, need), times) in volumes.iter().zip(&mut seconds) {
            let mut at = 0;
            let ranges = (0..urgent.records)
                .flat_map(|_| parts.iter())
                .map(|&part| {
                    let offset = random_offset(file, &mut state, part, TENSOR_GRAIN);
                    let aligned = AlignedRange::new(offset, part as usize, file.size, sink.clone(), at);
                    at += slot_bytes(part);
                    aligned.range
                })
                .collect();
            let started = Instant::now();
            // SAFETY: each range's bytes are its own aligned slot of `sink`,
            // which nothing else touches until the request, waited on here, ends.
            let request = unsafe { request(file, volume, need, &outstanding, ranges, Want::now(), false) }?;
            match request.wait() {
                Ended::Read { failed } => {
                    if let Some((_, error)) = failed.first() {
                        return Err(Error::Invalid(format!("a lone request's read: {error}")));
                    }
                }
                Ended::Panicked(panic) => panic.resume(),
            }
            times.push(started.elapsed().as_secs_f64());
        }
    }
    Ok(seconds)
}

/// `urgent`'s range line through `file` ("A volume's curve": the knee
/// depth): at each of its depths in turn, the rate and cores of that many
/// of its ranges kept in flight through the read engine, sampling until the
/// median's relative standard error drops to [`RANGE_REL_ERROR`] (bounded by
/// [`RANGE_MAX_PASSES`] and [`RANGE_DEPTH_CAP`]), stopping early only once
/// doubling past the best depth seen so far yields no improvement beyond
/// noise (a real plateau, never a single noisy step on a sublinear NVMe curve).
fn range_line(key: Volume, file: &Arc<SourceFile>, urgent: &Urgent) -> Result<Vec<Point>, Error> {
    let mut line = Vec::<Point>::new();
    let mut best: Option<Point> = None;
    for depth in urgent.depths() {
        let depth_began = Instant::now();
        let mut passes = Vec::with_capacity(RANGE_MAX_PASSES);
        for _ in 0..PASSES {
            passes.push(ranges_rate(key, file, urgent, depth)?);
        }
        let mut point = {
            let base = Curve::range_point(urgent, depth, 0., 0., 0.);
            Point::of_precise(base.read, base.window, &passes)
        };
        while passes.len() < RANGE_MAX_PASSES
            && depth_began.elapsed() < RANGE_DEPTH_CAP
            && point.rate > 0.
            && point.spread / point.rate > RANGE_REL_ERROR
        {
            passes.push(ranges_rate(key, file, urgent, depth)?);
            let base = Curve::range_point(urgent, depth, 0., 0., 0.);
            point = Point::of_precise(base.read, base.window, &passes);
        }
        let min_probed = depth >= EVERY_DEPTH_TO || point.window >= MIN_RANGE_PROBE_WINDOW;
        let plateau = min_probed
            && best.is_some_and(|best| {
                point.window >= 2 * best.window
                    && point.rate <= best.rate + best.spread + point.spread
                    && best.rate >= RANGE_KNEE_FRACTION * point.rate
            });
        if best.is_none_or(|best| point.rate > best.rate) {
            best = Some(point);
        }
        line.push(point);
        if plateau {
            break;
        }
    }
    Ok(line)
}

/// The bytes a second `file` reads at, and the cores the process runs,
/// with `depth` of `urgent`'s ranges in flight through the read engine:
/// ranges read ahead on a link of volume `key` whose knee is that many
/// ranges ([`Urgent::span`]), each its own zero-bounce [`AlignedRange`]
/// request of one piece at a random offset unaligned at the 32-byte grain a
/// model file stores tensors at, cycling its parts, from one submitter that
/// keeps more queued than the link admits, so the link alone holds the depth
/// as it does a decode's reads ahead, for [`PROBE_SECONDS`].
fn ranges_rate(key: Volume, file: &Arc<SourceFile>, urgent: &Urgent, depth: u64) -> Result<(f64, f64), Error> {
    let parts = &urgent.parts;
    let widest = *parts.iter().max().expect("a request has a range");
    let window = depth * urgent.span();
    let volume = VolumeReads { id: key, shape: Shape { due: window, stream_due: window, knee: window, ahead_read: urgent.whole_range(), due_read: urgent.whole_range(), cores: 0. } };
    // The pool's workers for its ranges are the probe's, while it runs.
    let need = scheduler::need(&volume);
    let outstanding = Arc::default();
    // Twice the depth and two more queued: the link, not the submitter,
    // holds what is in flight while the oldest is waited on.
    let queued = 2 * depth as usize + 2;
    let mut spare = (0..queued).map(|_| Arc::new(Buffer::with_headroom(widest as usize)) as Arc<dyn crate::Destination>).collect::<Vec<_>>();
    let mut flight = std::collections::VecDeque::<(scheduler::Handle, Arc<dyn crate::Destination>, u64)>::new();
    let (mut state, mut part, mut bytes) = (0x9e37_79b9_7f4a_7c15u64 ^ depth.wrapping_mul(0xbf58_476d_1ce4_e5b9), 0, 0);
    let end = |(handle, sink, length): (scheduler::Handle, Arc<dyn crate::Destination>, u64)| -> Result<(Arc<dyn crate::Destination>, u64), Error> {
        match handle.wait() {
            Ended::Read { failed } => match failed.first() {
                Some((_, error)) => Err(Error::Invalid(format!("a range line's read: {error}"))),
                None => Ok((sink, length)),
            },
            Ended::Panicked(panic) => panic.resume(),
        }
    };
    let cpu = process_cpu_seconds()?;
    let began = Instant::now();
    let until = began + std::time::Duration::from_secs_f64(PROBE_SECONDS);
    while Instant::now() < until {
        if flight.len() == queued {
            let (sink, length) = end(flight.pop_front().expect("a full queue"))?;
            spare.push(sink);
            bytes += length;
        }
        let length = parts[part];
        part = (part + 1) % parts.len();
        let offset = random_offset(file, &mut state, length, TENSOR_GRAIN);
        let sink = spare.pop().expect("a sink for every request queued");
        let aligned = AlignedRange::new(offset, length as usize, file.size, sink.clone(), 0);
        let ranges = vec![aligned.range];
        // SAFETY: each sink is one queued request's alone: it is reused only
        // once that request has ended, and the request holds it until then.
        flight.push_back((unsafe { request(file, &volume, &need, &outstanding, ranges, Want::expected(0, 1.), false) }?, sink, length));
    }
    for queued in flight {
        bytes += end(queued)?.1;
    }
    let wall = began.elapsed().as_secs_f64();
    Ok((bytes as f64 / wall, (process_cpu_seconds()? - cpu) / wall))
}

#[cfg(test)]
mod tests {
    use super::{range_knee, Curve, Urgent, WIDEST_WINDOW};

    /// A tensor wider than `WIDEST_WINDOW` still probes depth 1 so
    /// `range_knee` never sees an empty range line.
    #[test]
    fn urgent_depths_includes_one_when_widest_exceeds_widest_window() {
        let urgent = Urgent { parts: vec![WIDEST_WINDOW + 1024], records: 1 };
        assert_eq!(urgent.depths(), vec![1]);
        let line = vec![Curve::range_point(&urgent, 1, 1e9, 0.0, 0.1)];
        assert_eq!(range_knee(&line), urgent.span());
    }

    /// `WIDEST_WINDOW` is 64 MiB so large 8.66 MiB MoE experts (e.g. DeepSeek
    /// ~2.89 MiB per gate/up/down tensor) probe past 10 ranges up to 64 MiB.
    #[test]
    fn widest_window_is_64_mib_and_probes_deep_for_large_experts() {
        assert_eq!(WIDEST_WINDOW, 64 * 1024 * 1024);
        let deepseek = Urgent { parts: vec![3_026_944; 3], records: 8 };
        let depths = deepseek.depths();
        assert!(
            depths.last().copied().unwrap_or(0) >= 16,
            "expected >= 16 probed ranges for ~8.66 MiB expert, got {depths:?}"
        );
    }

    /// `Point::of_precise` uses the robust IQR-based median standard error so
    /// a single noisy pass does not inflate `spread` and make `range_knee`
    /// under-size NVMe queue depth.
    #[test]
    fn precise_range_point_ignores_single_outlier_and_finds_true_knee() {
        let urgent = Urgent { parts: vec![3_026_944; 3], records: 8 };
        // Depth 2 has 6.0 GB/s with one jitter outlier (4.0 GB/s); depth 8
        // saturates at 10.0 GB/s. With `Point::of_precise`, depth 2's spread
        // stays tight so `range_knee` picks depth 8, not depth 2.
        let d2_passes = vec![(6.0e9, 0.2), (6.05e9, 0.2), (5.95e9, 0.2), (6.02e9, 0.2), (4.0e9, 0.2), (5.98e9, 0.2), (6.01e9, 0.2)];
        let d8_passes = vec![(10.0e9, 0.4), (10.05e9, 0.4), (9.95e9, 0.4), (10.02e9, 0.4), (9.98e9, 0.4)];
        let p2_base = Curve::range_point(&urgent, 2, 0., 0., 0.);
        let p8_base = Curve::range_point(&urgent, 8, 0., 0., 0.);
        let p2 = super::Point::of_precise(p2_base.read, p2_base.window, &d2_passes);
        let p8 = super::Point::of_precise(p8_base.read, p8_base.window, &d8_passes);
        assert!(p2.spread / p2.rate < 0.02, "robust spread should stay tight despite 1 outlier: {:?}", p2);
        assert_eq!(range_knee(&[p2, p8]), p8.window);
    }

    /// On a flat/noisy `lone` curve (like RTX 5090 `0dc511` with 6 MiB ranges),
    /// `due_read` must not collapse to `whole_range()` (`8192 KiB`): it picks
    /// the smallest tied size `>= 512 KiB` so multi-MB expert parts stripe
    /// across parallel reads and `queue_depth()` stays well above 10.
    #[test]
    fn flat_noisy_lone_curve_does_not_collapse_due_read_to_whole_range() {
        const KIB: u64 = 1024;
        const MIB: u64 = 1024 * 1024;
        let urgent = Urgent { parts: vec![6_120_000; 3], records: 8 };
        assert_eq!(urgent.whole_range(), 8 * MIB);
        let reads = urgent.reads();
        let points: Vec<super::Point> = reads
            .iter()
            .flat_map(|&read| {
                [1u64, 2, 4, 8, 16, 32]
                    .into_iter()
                    .filter(move |&d| d * read <= WIDEST_WINDOW)
                    .map(move |d| {
                        let window = d * read;
                        let rate = if window >= 32 * MIB { 8.11e9 } else { 8.11e9 * (window as f64 / (32 * MIB) as f64).sqrt() };
                        super::Point { read, window, rate, spread: 0.1e9, cores: 0.5 }
                    })
            })
            .collect();
        // Flat/noisy lone timings across all sizes from 128 KiB to 8192 KiB.
        let lone: Vec<super::Lone> = reads
            .iter()
            .enumerate()
            .map(|(i, &read)| super::Lone { read, seconds: 5.0e-3 + (i as f64) * 0.01e-3, error: 0.3e-3 })
            .collect();
        let ranges = vec![
            Curve::range_point(&urgent, 1, 2.0e9, 0.2e9, 0.2),
            Curve::range_point(&urgent, 4, 6.0e9, 0.2e9, 0.4),
            Curve::range_point(&urgent, 6, 7.9e9, 0.2e9, 0.5),
            Curve::range_point(&urgent, 8, 8.1e9, 0.2e9, 0.6),
        ];
        let shape = super::Shape::of(&points, Some(super::Request { urgent: &urgent, lone: &lone, ranges: &ranges }));
        assert_eq!(shape.due_read, 512 * KIB, "flat lone curve must pick smallest tied size >= 512 KiB, not 8192 KiB");
        assert!(shape.due_read < 8 * MIB);
        assert!(shape.queue_depth() > 10, "queue_depth must not starve pread pool: {}", shape.queue_depth());
    }

    /// Wide noise `spread` at `depth = 1` must never collapse `range_knee` to
    /// `depth = 1` when deeper depths reach much higher throughput.
    #[test]
    fn noisy_range_line_does_not_collapse_range_knee_to_depth_one() {
        let urgent = Urgent { parts: vec![6_120_000; 3], records: 8 };
        let line = vec![
            Curve::range_point(&urgent, 1, 1.5e9, 4.5e9, 0.2),
            Curve::range_point(&urgent, 2, 3.0e9, 3.5e9, 0.3),
            Curve::range_point(&urgent, 4, 5.8e9, 2.0e9, 0.4),
            Curve::range_point(&urgent, 8, 8.1e9, 0.5e9, 0.6),
        ];
        assert_eq!(range_knee(&line), 8 * urgent.span());
    }

    /// When a noisy/stalled `ranges` line never approaches the drive's
    /// saturation rate measured in `points`, `Shape::of` cross-checks against
    /// `points` and floors `knee` to the `points` saturation window (in whole
    /// ranges) so `knee` never collapses to `depth = 1`.
    #[test]
    fn collapsed_range_line_cross_checks_against_points_saturation_depth() {
        const MIB: u64 = 1024 * 1024;
        let urgent = Urgent { parts: vec![6_120_000; 3], records: 8 };
        let points = vec![
            super::Point { read: 512 * 1024, window: 4 * MIB, rate: 2.5e9, spread: 0.1e9, cores: 0.3 },
            super::Point { read: 512 * 1024, window: 16 * MIB, rate: 6.2e9, spread: 0.1e9, cores: 0.4 },
            super::Point { read: 512 * 1024, window: 32 * MIB, rate: 8.11e9, spread: 0.1e9, cores: 0.5 },
            super::Point { read: 512 * 1024, window: 64 * MIB, rate: 8.10e9, spread: 0.1e9, cores: 0.5 },
        ];
        let lone = vec![super::Lone { read: 512 * 1024, seconds: 5.0e-3, error: 0.2e-3 }];
        // Stalled range line peaking at 1.55 GB/s at depth 1 (vs 8.11 GB/s in points).
        let ranges = vec![
            Curve::range_point(&urgent, 1, 1.55e9, 0.4e9, 0.2),
            Curve::range_point(&urgent, 2, 1.50e9, 0.4e9, 0.2),
        ];
        let shape = super::Shape::of(&points, Some(super::Request { urgent: &urgent, lone: &lone, ranges: &ranges }));
        assert!(shape.knee >= 32 * MIB, "stalled range line must floor knee to points saturation (32 MiB), got {}", shape.knee);
        assert_eq!(shape.knee % urgent.span(), 0, "floored knee stays a multiple of urgent.span()");
        assert!(shape.queue_depth() > 10, "queue_depth must stay well above 10, got {}", shape.queue_depth());
    }

    /// `Shape::queue_depth()` decouples worker pool concurrency from large
    /// `due_read` / `ahead_read` sizes so even a poisoned 8 MiB shape never
    /// starves the `pread` pool to `queue_depth = 10`.
    #[test]
    fn queue_depth_stays_high_when_read_sizes_are_large() {
        const KIB: u64 = 1024;
        const MIB: u64 = 1024 * 1024;
        let poisoned = super::Shape {
            due: 64 * MIB,
            stream_due: 64 * MIB,
            knee: 6124 * KIB,
            due_read: 8 * MIB,
            ahead_read: 8 * MIB,
            cores: 0.5,
        };
        assert_eq!(poisoned.queue_depth(), 64 + 6 + 1);
        assert!(poisoned.queue_depth() > 10);
    }

    /// `Shape::stream_due` derives bulk-prefill depth directly from `Volume`'s
    /// curve and `stream_read` piece size: scales to `4 * WIDEST_WINDOW` for
    /// 8 MiB bulk pieces on fast NVMe (even when 256 KiB decode `due` saturates
    /// at 64 MiB), `2 * WIDEST_WINDOW` for 4 MiB bulk pieces, and stays at
    /// `due` on early-plateauing drives (`due < 32 MiB`) without inflating
    /// decode `due` or `knee`.
    #[test]
    fn stream_due_scales_from_volume_curve_without_inflating_decode_due() {
        const KIB: u64 = 1024;
        const MIB: u64 = 1024 * 1024;
        // 1. Fast Gen5 NVMe with 8 MiB experts (`ahead_read = 8 MiB`, `due_read = 256 KiB`,
        //    `due = 64 MiB`) even when the widest line plateaus at 16 MiB.
        let urgent = Urgent { parts: vec![3 * MIB; 3], records: 8 };
        let gen5_points = vec![
            super::Point { read: 256 * KIB, window: 8 * MIB, rate: 8.0e9, spread: 0.1e9, cores: 0.4 },
            super::Point { read: 256 * KIB, window: 64 * MIB, rate: 12.9e9, spread: 0.1e9, cores: 0.6 },
            super::Point { read: 4 * MIB, window: 16 * MIB, rate: 12.8e9, spread: 0.1e9, cores: 0.5 },
            super::Point { read: 4 * MIB, window: 64 * MIB, rate: 12.9e9, spread: 0.1e9, cores: 0.5 },
        ];
        let lone = vec![
            super::Lone { read: 256 * KIB, seconds: 0.8e-3, error: 0.05e-3 },
            super::Lone { read: 4 * MIB, seconds: 1.4e-3, error: 0.05e-3 },
        ];
        let ranges = vec![
            Curve::range_point(&urgent, 2, 10.0e9, 0.1e9, 0.4),
            Curve::range_point(&urgent, 4, 12.8e9, 0.1e9, 0.5),
        ];
        let s5 = super::Shape::of(&gen5_points, Some(super::Request { urgent: &urgent, lone: &lone, ranges: &ranges }));
        assert_eq!(s5.due, 64 * MIB);
        assert_eq!(s5.stream_read(), 4 * MIB);
        assert_eq!(s5.stream_due, 128 * MIB);

        // 2. 8 MiB `ahead_read` on fast NVMe (`due = 64 MiB`) scales to `256 MiB` (`4 * WIDEST_WINDOW`).
        let urgent_8m = Urgent { parts: vec![6 * MIB; 3], records: 8 };
        let ranges_8m = vec![
            Curve::range_point(&urgent_8m, 2, 10.0e9, 0.1e9, 0.4),
            Curve::range_point(&urgent_8m, 4, 12.8e9, 0.1e9, 0.5),
        ];
        let s5_8m = super::Shape::of(&gen5_points, Some(super::Request { urgent: &urgent_8m, lone: &lone, ranges: &ranges_8m }));
        assert_eq!(s5_8m.due, 64 * MIB);
        assert_eq!(s5_8m.stream_read(), 8 * MIB);
        assert_eq!(s5_8m.stream_due, 256 * MIB);

        // 3. Slow early-plateauing drive (`due = 16 MiB < 32 MiB`): no inflation past `due`.
        let slow = vec![
            super::Point { read: 2 * MIB, window: 4 * MIB, rate: 1.0e9, spread: 0.05e9, cores: 0.2 },
            super::Point { read: 2 * MIB, window: 8 * MIB, rate: 1.5e9, spread: 0.05e9, cores: 0.2 },
            super::Point { read: 2 * MIB, window: 16 * MIB, rate: 1.5e9, spread: 0.05e9, cores: 0.2 },
        ];
        let s_slow = super::Shape::of(&slow, None);
        assert_eq!(s_slow.due, 16 * MIB);
        assert_eq!(s_slow.stream_due, s_slow.due);
    }
}
