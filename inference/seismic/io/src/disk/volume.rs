use super::file::SourceFile;
use super::platform::{evict, uncached, volume_key};
use super::probe::{Curve, Urgent, VolumeLines, WIDEST_WINDOW};
use crate::scheduler::MAX_WORKERS;
use super::OpenFile;
use crate::scheduler::Standing;
use crate::{Error, Volume};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::sync::{Arc, Mutex, OnceLock};

/// How a reader reads the volume its file lies on: its link's shape, as the
/// volume's curve gives it for the reader's request ([`VolumeLines::shape`]).
#[derive(Clone, Debug)]
pub(crate) struct VolumeReads {
    pub(crate) id: Volume,
    pub(crate) shape: Shape,
}

/// Unpriced queues are bounded by the read pool's memory and worker
/// limits. Only a measured workload can reserve compute cores.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ReadWindow {
    Resources,
    /// Only the measured worker arm is available. The same depth applies
    /// to every class, including mixed small ranges.
    Opening { cores: f64 },
    Observed { cores: f64, stream_read: u64 },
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
    /// Depth paired with the observed bulk piece size.
    pub stream_due: u64,
    pub knee: u64,
    pub ahead_read: u64,
    pub due_read: u64,
    pub window: ReadWindow,
}

impl std::fmt::Display for Shape {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "due {} KiB (stream {} KiB) in {} KiB reads, ahead {} KiB in {} KiB reads, {:?}",
            self.due >> 10,
            self.stream_due >> 10,
            self.due_read >> 10,
            self.knee >> 10,
            self.ahead_read >> 10,
            self.window,
        )
    }
}

impl Shape {
    /// Divide the read pool's window among its workers before observations
    /// exist. These are limits on outstanding work, not a saturation claim.
    pub(crate) const PENDING: Self = Self {
        due: WIDEST_WINDOW,
        stream_due: WIDEST_WINDOW,
        knee: WIDEST_WINDOW,
        ahead_read: WIDEST_WINDOW / MAX_WORKERS as u64,
        due_read: WIDEST_WINDOW / MAX_WORKERS as u64,
        window: ReadWindow::Resources,
    };

    pub(crate) fn pending_for(urgent: Option<&Urgent>) -> Self {
        let mut shape = Self::PENDING;
        if let Some(request) = urgent {
            let piece = request.whole_range().min(shape.ahead_read);
            shape.ahead_read = piece;
            shape.due_read = piece;
        }
        shape
    }

    pub fn stream_read(&self) -> u64 {
        match self.window {
            ReadWindow::Resources | ReadWindow::Opening { .. } => self.ahead_read,
            ReadWindow::Observed { stream_read, .. } => stream_read,
        }
    }

    /// The size a piece is cut at for `standing`.
    pub(crate) fn read(&self, standing: Standing) -> u64 {
        match standing {
            Standing::Parked => self.due_read,
            Standing::Streamed => self.stream_read(),
            Standing::Ahead => self.ahead_read,
        }
    }

    /// Bridge at most one aligned block, the smallest possible hole
    /// between aligned ranges. Larger holes require evidence that an
    /// extra read costs more than transferring and copying the gap.
    pub fn coalesce_gap(&self) -> u64 {
        super::ALIGNMENT.min(self.due_read)
    }

    /// A measured opening has an exact worker depth. The full grid
    /// admits its nominal cut counts and one crossing piece. A short
    /// fragment can occupy a worker too, so preserve the whole worker
    /// budget where a measured cut would otherwise starve the pool.
    /// Per-class byte windows still apply to every issue.
    pub fn queue_depth(&self) -> u64 {
        let due = self.due.div_ceil(self.due_read)
            .max(self.stream_due.div_ceil(self.stream_read()));
        let pieces = due + self.knee.div_ceil(self.ahead_read) + 1;
        match self.window {
            ReadWindow::Observed { .. } => pieces.max(MAX_WORKERS as u64),
            ReadWindow::Resources => pieces,
            ReadWindow::Opening { .. } => self.due / self.due_read,
        }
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
        Shape { due: self.demand, stream_due: self.demand, knee: self.window, ahead_read: self.read, due_read: self.demand_read, window: ReadWindow::Observed { cores: self.cores, stream_read: self.demand_read } }
    }
}

impl Curve {
    /// The rule a curve is kept by, a term of a stored curve's key, so a
    /// curve probed by another is probed again. Version 11 measures
    /// the queue with single-block gap limits, retains the operating
    /// pair for bulk work and stops on mutually supported plateaus.
    /// Version 10 added Windows concurrent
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
    pub const SCHEMA: u64 = 11;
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

/// Reserve only measured worker time. The largest open shard on each volume
/// supplies the uncached workload if this request has no adopted service.
pub fn read_cores<'a, S: AsRef<OpenFile> + 'a>(sources: impl IntoIterator<Item = &'a S>, urgent: &Urgent) -> Result<f64, Error> {
    opening(sources.into_iter().map(AsRef::as_ref), urgent).map(|(_, cores)| cores)
}

/// Snapshot every volume under its own adoption lock. Reserve each
/// volume once even when many shard paths belong to the same device.
pub(super) fn opening<'a>(
    sources: impl IntoIterator<Item = &'a OpenFile>,
    urgent: &Urgent,
) -> Result<(BTreeMap<Volume, Shape>, f64), Error> {
    let mut volumes = BTreeMap::<Volume, &OpenFile>::new();
    for file in sources {
        if file.size() > 0 {
            let entry = volumes.entry(volume_key(file.file())?).or_insert(file);
            if file.size() > entry.size() {
                *entry = file;
            }
        }
    }
    let mut total = 0.;
    let mut shapes = BTreeMap::new();
    for source in volumes.into_values() {
        let (id, lines) = volume_lines(source.file())?;
        let mut lines = lines.lock().expect("a volume's lines");
        let cores = lines.opening_cores(urgent, source.size(), || {
            super::probe::opening_points(&SourceFile {
                path: source.path().into(),
                size: source.size(),
                through: uncached(source.file(), source.path())?,
            }, urgent)
        })?;
        shapes.insert(id, lines.shape(Some(urgent)));
        total += cores;
    }
    Ok((shapes, total))
}
