use super::file::SourceFile;
use super::platform::{evict, uncached, volume_key};
use super::probe::{Curve, Urgent, VolumeLines, WIDEST_WINDOW};
use super::OpenFile;
use crate::scheduler::Standing;
use crate::{Error, Volume};
use std::collections::HashMap;
use std::fs::File;
use std::sync::{Arc, Mutex, OnceLock};

/// How a reader reads the volume its file lies on: its link's shape, as the
/// volume's curve gives it for the reader's request ([`VolumeLines::shape`]).
#[derive(Clone, Debug)]
pub(crate) struct VolumeReads {
    pub(crate) id: Volume,
    pub(crate) shape: Shape,
}

/// A link's depths, in bytes in flight, and its read sizes ("A volume's
/// curve", "Order and depth"): due pieces join the due bytes in flight up
/// to `due`; a piece read ahead joins the parked bytes and those read
/// ahead in flight up to `knee`, while nothing parked is queued.
/// Due pieces are cut at `due_read`, the others at `ahead_read`.
/// Its reads at once occupy `cores` of the host's processors (the cores
/// its threads ran, in seconds a second).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub due: u64,
    /// Bulk-prefill (`Standing::Streamed`) in-flight byte depth derived from
    /// the volume's measured curve (`Shape::of`): widens past decode's `due`
    /// only when the volume's widest-read line benefits from deeper bulk
    /// concurrency, without touching decode's `due` or `knee`.
    pub stream_due: u64,
    pub knee: u64,
    pub ahead_read: u64,
    pub due_read: u64,
    pub cores: f64,
}

impl std::fmt::Display for Shape {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "due {} KiB (stream {} KiB) in {} KiB reads, knee {} KiB in {} KiB reads, {:.2} cores",
            self.due >> 10,
            self.stream_due >> 10,
            self.due_read >> 10,
            self.knee >> 10,
            self.ahead_read >> 10,
            self.cores,
        )
    }
}

impl Shape {
    /// How a volume is read before any probe of it: 1 MiB reads (avoiding
    /// 128 KiB fragmentation on NVMe/SSD drives), a [`WIDEST_WINDOW`] (64 MiB)
    /// knee so speculative read-ahead sustains `QD >= 4` for 8 MiB MoE experts
    /// (GLM-5.3, DeepSeek) on Apple Silicon and NVMe SSDs instead of capping at
    /// `QD = 1`, a [`WIDEST_WINDOW`] due depth, and a `2 * WIDEST_WINDOW`
    /// bulk-prefill `stream_due` depth.
    pub(crate) const PENDING: Self = Self {
        due: WIDEST_WINDOW,
        stream_due: WIDEST_WINDOW * 2,
        knee: WIDEST_WINDOW,
        ahead_read: 1024 * 1024,
        due_read: 1024 * 1024,
        cores: 0.,
    };

    /// Unprobed fallback shape for `urgent`: starts from [`Self::PENDING`]
    /// (`knee = WIDEST_WINDOW`), sizes `ahead_read` and `due_read` to
    /// `urgent.whole_range().clamp(1 << 20, 4 << 20)` so large experts are not
    /// fragmented at 1 MiB, and raises `knee` (and `due`) to at least `4` full
    /// expert spans when `4 * expert_bytes` exceeds [`WIDEST_WINDOW`] so
    /// `QD = 4` stays full for speculative read-ahead.
    pub(crate) fn pending_for(urgent: Option<&Urgent>) -> Self {
        let mut shape = Self::PENDING;
        if let Some(urgent) = urgent {
            let read = urgent.whole_range().clamp(1 << 20, 4 << 20);
            shape.ahead_read = read;
            shape.due_read = read;
            let expert_bytes: u64 = urgent.parts.iter().copied().sum();
            let qd4 = expert_bytes.saturating_mul(4);
            if qd4 > shape.knee {
                shape.knee = qd4;
                shape.due = shape.due.max(shape.knee);
                shape.stream_due = shape.stream_due.max(shape.due);
            }
        }
        shape
    }

    /// Bulk read piece size for `Standing::Streamed` (prompt conveyor) reads:
    /// at least 4 MiB so sequential prefill transfers are not fragmented at
    /// decode's latency-tuned `due_read` (256 KiB–1 MiB).
    pub fn stream_read(&self) -> u64 {
        self.ahead_read.max(4 * 1024 * 1024)
    }

    /// The size a piece is cut at for `standing`.
    pub(crate) fn read(&self, standing: Standing) -> u64 {
        match standing {
            Standing::Parked => self.due_read,
            Standing::Streamed => self.stream_read(),
            Standing::Ahead => self.ahead_read,
        }
    }

    /// Maximum gap between aligned ranges coalesced into a single read:
    /// derived from `due_read` (never larger than one due piece).
    pub fn coalesce_gap(&self) -> u64 {
        (self.due_read / 8).max(super::ALIGNMENT)
    }

    /// Its queue depth, in pieces: each depth in the pieces its reads are
    /// cut in (capped at 1 MiB per piece so large `due_read`/`ahead_read`
    /// sizes never starve the worker pool on NVMe volumes), and one piece
    /// past them. The read pool holds no more workers for a device than the
    /// deepest of its claims' links' queue depths, so pieces submitted past
    /// it, however many, start no worker.
    pub fn queue_depth(&self) -> u64 {
        const MAX_PIECE_FOR_QD: u64 = 1 << 20;
        let due_pieces = self
            .due
            .div_ceil(self.due_read.min(MAX_PIECE_FOR_QD))
            .max(self.stream_due.div_ceil(self.stream_read()));
        due_pieces
            + self.knee.div_ceil(self.ahead_read.min(MAX_PIECE_FOR_QD))
            + 1
    }
}

/// How the rule before the curve read a volume for a request: five figures
/// a load reads as they were while the job probes the curve ("A volume's
/// curve"). Pieces were cut at `read` bytes, a demand request's at
/// `demand_read`; a demand piece joined the bytes in flight up to `demand`,
/// any other up to `window`; its reads occupied `cores`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EarlierChoice {
    pub window: u64,
    pub demand: u64,
    pub read: u64,
    pub demand_read: u64,
    pub cores: f64,
}

impl EarlierChoice {
    /// The rule's schema, a term of its stored choice's key.
    pub const SCHEMA: u64 = 3;

    /// Its figures as a link's shape: a demand piece is due, any other read
    /// ahead, which joined every byte in flight up to `window`.
    pub(crate) fn shape(&self) -> Shape {
        Shape { due: self.demand, stream_due: self.demand, knee: self.window, ahead_read: self.read, due_read: self.demand_read, cores: self.cores }
    }
}

impl Curve {
    /// The rule a curve is kept by, a term of a stored curve's key, so a
    /// curve probed by another is probed again: 10, Windows concurrent
    /// overlapped reads (`FILE_FLAG_OVERLAPPED`) replacing synchronous
    /// `FO_SYNCHRONOUS_IO` serialization to QD = 1 (9 added minimum probe
    /// depth/window for range lines, 95% peak-rate floor on `range_knee` with
    /// cross-check against `points`, and non-collapsing `due_read` tie-break;
    /// 8 allowed premature plateau / noisy `range_knee` collapse to depth 1 and
    /// `due_read` `.max()` collapse to `whole_range()`; 7 stopped on the first
    /// flat step and approximated the knee as `⌈D/R₁⌉`; 6 held the line by a
    /// thread a range and counted a range by its bytes; 5 had none and took
    /// the knee of the power-of-two read sizes; 4 timed one record of a
    /// request; [`EarlierChoice`] the rule before).
    pub const SCHEMA: u64 = 10;
}

/// Each volume's lines, by volume.
fn volume_lines(file: &File) -> Result<(Volume, Arc<Mutex<VolumeLines>>), Error> {
    static VOLUMES: OnceLock<Mutex<HashMap<Volume, Arc<Mutex<VolumeLines>>>>> = OnceLock::new();
    let key = volume_key(file)?;
    Ok((key, VOLUMES.get_or_init(Default::default).lock().expect("volumes").entry(key).or_default().clone()))
}

/// Read `source`'s volume for `urgent` by `curve` from now on.
/// Unprobed requests on the same volume are unaffected and continue to read
/// at the unprobed pending [`Shape`] until their own curve is adopted.
/// Each volume owns its own `VolumeLines` curve and shape without mutating
/// process-wide `LINK_STORAGE_NVME` defaults for other volumes.
pub fn adopt_volume(source: &impl AsRef<OpenFile>, urgent: Option<&Urgent>, curve: &Curve) -> Result<(), Error> {
    let source = source.as_ref();
    let (_, lines) = volume_lines(source.file())?;
    lines.lock().expect("a volume's lines").adopt(urgent, curve, source.size());
    Ok(())
}

/// Read `source`'s volume for `urgent` by the rule before the curve's
/// `choice` until a curve is adopted for it.
pub fn adopt_earlier(source: &impl AsRef<OpenFile>, urgent: Option<&Urgent>, choice: EarlierChoice) -> Result<(), Error> {
    let (_, lines) = volume_lines(source.as_ref().file())?;
    lines.lock().expect("a volume's lines").adopt_earlier(urgent, choice);
    Ok(())
}

/// Probe `source`'s volume for `urgent`, reading it and evicting the file's
/// pages to time its storage: run only where nothing waits on it (the
/// measurement job, a tool), and read by its curve from now on.
pub fn probe_volume(source: &impl AsRef<OpenFile>, urgent: Option<&Urgent>) -> Result<Curve, Error> {
    let source = source.as_ref();
    let (key, lines) = volume_lines(source.file())?;
    // Held across the probe: no probe shares the storage with another of
    // the volume, and other volumes' readers wait on none of it.
    let mut lines = lines.lock().expect("a volume's lines");
    let probed = Arc::new(SourceFile { path: source.path().into(), size: source.size(), through: uncached(source.file(), source.path())? });
    evict(source.file(), source.size())?;
    lines.probe(key, &probed, urgent)
}

impl VolumeReads {
    /// How `file` is read for `urgent`: by its volume's shape for it. A
    /// reader measures nothing.
    pub(crate) fn of(file: &File, urgent: Option<&Urgent>) -> Result<Self, Error> {
        let (id, lines) = volume_lines(file)?;
        let shape = lines.lock().expect("a volume's lines").shape(urgent);
        Ok(Self { id, shape })
    }
}

/// How `source`'s volume is read for `urgent` now: its link's shape.
pub fn link_shape(source: &impl AsRef<OpenFile>, urgent: Option<&Urgent>) -> Result<Shape, Error> {
    Ok(VolumeReads::of(source.as_ref().file(), urgent)?.shape)
}

/// The cores the read engine's workers occupy reading the volumes `sources`
/// lie on for `urgent`, each at its deepest at once: each distinct
/// volume's, as its probe measured them ("A volume's curve").
pub fn read_cores<'a, S: AsRef<OpenFile> + 'a>(sources: impl IntoIterator<Item = &'a S>, urgent: &Urgent) -> Result<f64, Error> {
    let mut volumes = Vec::<VolumeReads>::new();
    for source in sources {
        let volume = VolumeReads::of(source.as_ref().file(), Some(urgent))?;
        if !volumes.iter().any(|known| known.id == volume.id) {
            volumes.push(volume);
        }
    }
    Ok(volumes.iter().map(|volume| volume.shape.cores).sum())
}
