//! Persistent SSD prefix checkpoint store for KV, recurrent (GatedDeltaNet /
//! Mamba), and drafter head states.
//!
//! Each retained checkpoint is stored as a self-contained `.magckpt` file with
//! a small header (`PrefixKey`, `ExportedMethodCheckpoint`, model & state
//! layout fingerprints, CRC-32 checksums) followed by the raw length-prefixed
//! tensor payload (`ExportedResumeState`).
//!
//! At startup [`DiskPrefixStore::open`] scans only the small headers (a few KiB
//! per entry) to build an in-memory prefix index. Lookups run completely in
//! memory without touching disk when RAM already holds an equal or deeper
//! prefix; on a RAM miss (e.g. cold restart or memory-pressure eviction), only
//! the matched checkpoint's payload is streamed sequentially from SSD,
//! integrity-checked, and materialized into the executor's state stores.

use crate::prefix_cache::{CachePoint, MIN_PREFIX_HIT, PrefixKey, PrefixPath};
use magnitude_executor::{ExportedResumeState, ResumeState};
use magnitude_family_contracts::TokenId;
use magnitude_generation::{
    CheckpointCompatibility, ExportedDraftTail, ExportedMethodCheckpoint, MethodCheckpoint,
};
use magnitude_state::{ExportedCheckpoint, ExportedHistoryDomain};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const FILE_MAGIC_V1: &[u8; 8] = b"MAGPCKC1";
const FILE_MAGIC_V2: &[u8; 8] = b"MAGPCKC2";
const RESUME_V2_MAGIC: &[u8; 8] = b"MAGRSUM2";
const PREAMBLE_BYTES: u64 = 32;
const MAX_HEADER_BYTES: u64 = 64 << 20;
const IO_BUF_BYTES: usize = 4 << 20;
const FILE_EXTENSION: &str = "magckpt";
const CHUNK_DIR: &str = "chunks";
const CHUNK_EXTENSION: &str = "magblk";

/// Number of logical KV rows grouped into one immutable content-addressed
/// super-block (`<root>/chunks/<sha256>.magblk`). At 512 rows, a 32K context
/// splits into ~64 sequential ~7.5 MiB blocks: near-peak NVMe streaming speed
/// on load while deduplicating ~80% of per-turn SSD writes across multi-turn
/// continuations and parallel branches.
const CHUNK_ROWS: usize = 512;

/// Default fallback minimum prompt/prefix length before persisting a
/// checkpoint to SSD when measured prefill pricing is not yet available.
pub const DEFAULT_MIN_PERSIST_TOKENS: usize = 2048;

/// Default compute-cost admission gate: only persist prefixes whose modeled
/// cold prefill time is at least 3.0 seconds.
pub const DEFAULT_MIN_PREFILL_SECONDS: f64 = 3.0;

/// Default minimum payoff ratio (`saved_prefill_seconds / write_gib`): prevents
/// dumping a ~144 MiB recurrent bank for sub-second prefill savings.
pub const DEFAULT_MIN_SECONDS_PER_GIB: f64 = 10.0;

/// Default minimum new tokens on the same prefix lineage before writing another
/// SSD checkpoint.
pub const DEFAULT_MIN_DELTA_TOKENS: usize = 512;

/// Default minimum new tokens on the same prefix lineage before persisting an
/// intermediate `CachePoint::PromptBoundary` / branch checkpoint.
pub const DEFAULT_BOUNDARY_MIN_DELTA_TOKENS: usize = 2048;

/// Default global disk budget across all `(model, layout)` partitions under
/// `prefix_checkpoints/`: 4 GiB. Easily raised via
/// `MAGNITUDE_PREFIX_CACHE_MAX_MB` (e.g. `20480` or `51200` for 20-50 GiB).
pub const DEFAULT_MAX_DISK_BYTES: u64 = 4u64 << 30;

/// Default time-to-live for untouched checkpoints: 14 days.
pub const DEFAULT_TTL_SECONDS: u64 = 14 * 86_400;

/// Recency decay half-life used in value-aware eviction: 7 days, so daily
/// (~24 h) nightly reuse retains ~90.6% of its full value score.
const RECENCY_HALF_LIFE_SECONDS: f64 = 7.0 * 86_400.0;

/// Default hard free-space reserve floor in bytes (5 GiB).
pub const DEFAULT_FREE_SPACE_FLOOR_BYTES: u64 = 5u64 << 30;

/// Default hard free-space reserve floor as a percentage of total volume size.
pub const DEFAULT_FREE_SPACE_FLOOR_PERCENT: u8 = 5;

/// Default session idle debounce window before flushing a coalesced dirty RAM
/// prefix entry to SSD (seconds).
pub const DEFAULT_IDLE_FLUSH_SECONDS: u64 = 30;

/// Cooldown after an `ENOSPC` / storage-full error before attempting further
/// background checkpoint writes.
const ENOSPC_COOLDOWN: Duration = Duration::from_secs(300);

/// Maximum queued background checkpoint write jobs before non-terminal saves
/// back off rather than stalling the scheduler owner thread.
const ASYNC_WRITE_QUEUE_CAP: usize = 2;

#[cfg(target_os = "macos")]
const MACOS_BACKUP_EXCLUDE_XATTR: &[u8] = b"com.apple.metadata:com_apple_backup_excludeItem\0";

/// Standard binary plist encoding `"com.apple.backupd"` used by macOS
/// `tmutil addexclusion` to keep disposable caches out of APFS local snapshots
/// and Time Machine backups.
#[cfg(target_os = "macos")]
const MACOS_BACKUP_EXCLUDE_PLIST: [u8; 61] = [
    98, 112, 108, 105, 115, 116, 48, 48, 95, 16, 17, 99, 111, 109, 46, 97, 112, 112, 108, 101, 46,
    98, 97, 99, 107, 117, 112, 100, 8, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 28,
];

#[cfg(target_os = "macos")]
fn disable_page_cache(file: &File) {
    use std::os::fd::AsRawFd;
    // Bypass macOS Unified Buffer Cache for large `.magckpt` I/O so checkpoint
    // writes/reads do not displace wired Metal expert-bank slots.
    unsafe {
        libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1);
    }
}

#[cfg(not(target_os = "macos"))]
fn disable_page_cache(_file: &File) {}

#[cfg(target_os = "macos")]
fn exclude_from_backups(path: &Path) {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let Ok(c_path) = CString::new(path.as_os_str().as_bytes()) else {
        return;
    };
    let rc = unsafe {
        libc::setxattr(
            c_path.as_ptr(),
            MACOS_BACKUP_EXCLUDE_XATTR.as_ptr().cast(),
            MACOS_BACKUP_EXCLUDE_PLIST.as_ptr().cast(),
            MACOS_BACKUP_EXCLUDE_PLIST.len(),
            0,
            0,
        )
    };
    if rc != 0 {
        tracing::debug!(
            path = %path.display(),
            error = %io::Error::last_os_error(),
            "could not mark persistent prefix cache directory excluded from macOS backups"
        );
    }
}

#[cfg(not(target_os = "macos"))]
fn exclude_from_backups(_path: &Path) {}

/// Query `(available_bytes, total_bytes)` for the filesystem hosting `path`.
#[cfg(unix)]
fn volume_space(path: &Path) -> Option<(u64, u64)> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let c_path = CString::new(path.as_os_str().as_bytes()).ok()?;
    let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(c_path.as_ptr(), &mut stat) } != 0 {
        return None;
    }
    let unit = if stat.f_frsize > 0 {
        stat.f_frsize as u64
    } else {
        stat.f_bsize as u64
    };
    let avail = (stat.f_bavail as u64).saturating_mul(unit);
    let total = (stat.f_blocks as u64).saturating_mul(unit);
    Some((avail, total))
}

#[cfg(not(unix))]
fn volume_space(_path: &Path) -> Option<(u64, u64)> {
    None
}

fn is_storage_full_error(err: &io::Error) -> bool {
    if err.kind() == io::ErrorKind::StorageFull {
        return true;
    }
    #[cfg(unix)]
    if matches!(err.raw_os_error(), Some(code) if code == libc::ENOSPC || code == libc::EDQUOT) {
        return true;
    }
    #[cfg(windows)]
    if matches!(err.raw_os_error(), Some(112 | 39)) {
        return true;
    }
    false
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Bump file modification time on cache hit so TTL and 7-day decay persist
/// across process restarts without rewriting payload bytes.
fn touch_mtime(path: &Path) {
    if let Ok(file) = fs::OpenOptions::new().write(true).open(path) {
        let _ = file.set_modified(SystemTime::now());
    }
}

fn env_truthy(name: &str) -> bool {
    std::env::var(name).ok().is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

type VolumeSpaceProbe = Arc<dyn Fn(&Path) -> Option<(u64, u64)> + Send + Sync>;

/// Configuration for [`DiskPrefixStore`].
#[derive(Clone, Debug, PartialEq)]
pub struct DiskPrefixConfig {
    /// Global root shared across all `(model, layout)` partitions (e.g.
    /// `<cache_root>/prefix_checkpoints`). Global disk cap, TTL, and
    /// free-space reserve checks operate across every partition under this
    /// directory.
    pub base_dir: PathBuf,
    /// Directory where this active `(model, layout)` partition stores its
    /// `.magckpt` manifests and `chunks/` super-blocks.
    pub root: PathBuf,
    /// SHA-256 fingerprint identifying the exact model weights / package.
    pub model_identity: [u8; 32],
    /// SHA-256 fingerprint of the executor domain's target + head + boundary
    /// tensor layout (`ExecutorDomain::state_layout_fingerprint`).
    pub layout_fingerprint: [u8; 32],
    /// Global maximum bytes kept across `base_dir` (all models combined). `0`
    /// disables persistence.
    pub max_bytes: u64,
    /// Fallback minimum prompt/prefix position eligible for disk persistence
    /// when modeled prefill pricing is not yet available.
    pub min_tokens: usize,
    /// Compute-cost admission gate: minimum estimated cold prefill seconds
    /// saved before persisting to SSD (`0.0` disables time gating).
    pub min_prefill_seconds: f64,
    /// Minimum payoff ratio (`saved_prefill_seconds / write_gib`) before
    /// persisting to SSD (`0.0` disables ratio gating).
    pub min_seconds_per_gib: f64,
    /// Time-to-live in seconds for untouched checkpoints (`0` disables TTL).
    pub ttl_seconds: u64,
    /// Minimum free bytes that must remain on the volume after a write
    /// (`0` disables the byte floor).
    pub free_space_floor_bytes: u64,
    /// Minimum percentage of total volume capacity that must remain free after
    /// a write (`0` disables the percentage floor).
    pub free_space_floor_percent: u8,
    /// Session idle debounce window before flushing coalesced dirty RAM prefix
    /// entries to SSD (`0` disables idle debounce flush).
    pub idle_flush_seconds: u64,
}

impl DiskPrefixConfig {
    /// Resolve the sibling `prefix_checkpoints` base directory for `cache_dir`
    /// so `seismic_io::Store` sweeps inside `kernels/` never delete checkpoints.
    pub fn resolve_base_dir(cache_dir: &Path) -> PathBuf {
        if cache_dir.file_name().is_some_and(|name| name == "kernels") {
            cache_dir
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .unwrap_or(cache_dir)
                .join("prefix_checkpoints")
        } else {
            cache_dir.join("prefix_checkpoints")
        }
    }

    /// Construct a standalone partition configuration with compute/free-space
    /// gates disabled by default (convenient for isolated tests or callers
    /// that configure explicit gates via builder methods).
    pub fn for_partition(
        root: PathBuf,
        model_identity: [u8; 32],
        layout_fingerprint: [u8; 32],
        max_bytes: u64,
        min_tokens: usize,
    ) -> Self {
        Self {
            base_dir: root.clone(),
            root,
            model_identity,
            layout_fingerprint,
            max_bytes,
            min_tokens,
            min_prefill_seconds: 0.0,
            min_seconds_per_gib: 0.0,
            ttl_seconds: DEFAULT_TTL_SECONDS,
            free_space_floor_bytes: 0,
            free_space_floor_percent: 0,
            idle_flush_seconds: 0,
        }
    }

    pub fn with_base_dir(mut self, base_dir: PathBuf) -> Self {
        self.base_dir = base_dir;
        self
    }

    pub fn with_compute_gate(
        mut self,
        min_prefill_seconds: f64,
        min_seconds_per_gib: f64,
    ) -> Self {
        self.min_prefill_seconds = min_prefill_seconds.max(0.0);
        self.min_seconds_per_gib = min_seconds_per_gib.max(0.0);
        self
    }

    pub fn with_ttl_seconds(mut self, ttl_seconds: u64) -> Self {
        self.ttl_seconds = ttl_seconds;
        self
    }

    pub fn with_free_space_floor(mut self, floor_bytes: u64, floor_percent: u8) -> Self {
        self.free_space_floor_bytes = floor_bytes;
        self.free_space_floor_percent = floor_percent.min(95);
        self
    }

    pub fn with_idle_flush_seconds(mut self, idle_flush_seconds: u64) -> Self {
        self.idle_flush_seconds = idle_flush_seconds;
        self
    }

    /// Build a partition configuration rooted under `cache_dir/prefix_checkpoints`
    /// (or `MAGNITUDE_PREFIX_CACHE_DIR` when set).
    ///
    /// **Opt-in by default**: returns `None` unless `MAGNITUDE_PREFIX_CACHE_ENABLE`
    /// is explicitly set to a truthy value (`1`, `true`, `yes`, `on`), and
    /// respects `MAGNITUDE_PREFIX_CACHE_DISABLE=1` and
    /// `MAGNITUDE_PREFIX_CACHE_MAX_MB=0` as explicit kill-switches.
    pub fn from_cache_dir(
        cache_dir: &Path,
        model_identity: [u8; 32],
        layout_fingerprint: [u8; 32],
    ) -> Option<Self> {
        if !env_truthy("MAGNITUDE_PREFIX_CACHE_ENABLE")
            || env_truthy("MAGNITUDE_PREFIX_CACHE_DISABLE")
        {
            return None;
        }
        Self::from_cache_dir_enabled(cache_dir, model_identity, layout_fingerprint)
    }

    /// Like [`Self::from_cache_dir`], assuming the caller has already opted in
    /// (e.g. via an application setting or explicit enable flag).
    pub fn from_cache_dir_enabled(
        cache_dir: &Path,
        model_identity: [u8; 32],
        layout_fingerprint: [u8; 32],
    ) -> Option<Self> {
        if env_truthy("MAGNITUDE_PREFIX_CACHE_DISABLE") {
            return None;
        }
        let max_bytes = match std::env::var("MAGNITUDE_PREFIX_CACHE_MAX_MB") {
            Ok(raw) => match raw.trim().parse::<u64>() {
                Ok(0) => return None,
                Ok(mb) => mb.saturating_mul(1 << 20),
                Err(_) => DEFAULT_MAX_DISK_BYTES,
            },
            Err(_) => DEFAULT_MAX_DISK_BYTES,
        };
        let base_dir = match std::env::var_os("MAGNITUDE_PREFIX_CACHE_DIR") {
            Some(override_dir) if !override_dir.is_empty() => PathBuf::from(override_dir),
            _ => Self::resolve_base_dir(cache_dir),
        };
        let partition = format!(
            "{}-{}",
            hex_prefix(&model_identity, 8),
            hex_prefix(&layout_fingerprint, 8),
        );
        let min_tokens = std::env::var("MAGNITUDE_PREFIX_CACHE_MIN_TOKENS")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .map_or(DEFAULT_MIN_PERSIST_TOKENS, |n| n.max(MIN_PREFIX_HIT));
        let min_prefill_seconds = std::env::var("MAGNITUDE_PREFIX_CACHE_MIN_PREFILL_MS")
            .ok()
            .and_then(|raw| raw.trim().parse::<u64>().ok())
            .map_or(DEFAULT_MIN_PREFILL_SECONDS, |ms| ms as f64 / 1000.0);
        let ttl_seconds = std::env::var("MAGNITUDE_PREFIX_CACHE_TTL_DAYS")
            .ok()
            .and_then(|raw| raw.trim().parse::<u64>().ok())
            .map_or(DEFAULT_TTL_SECONDS, |days| days.saturating_mul(86_400));
        let free_space_floor_bytes = std::env::var("MAGNITUDE_PREFIX_CACHE_FREE_FLOOR_MB")
            .ok()
            .and_then(|raw| raw.trim().parse::<u64>().ok())
            .map_or(DEFAULT_FREE_SPACE_FLOOR_BYTES, |mb| mb.saturating_mul(1 << 20));
        let idle_flush_seconds = std::env::var("MAGNITUDE_PREFIX_CACHE_IDLE_SECS")
            .ok()
            .and_then(|raw| raw.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_IDLE_FLUSH_SECONDS);
        Some(Self {
            root: base_dir.join(partition),
            base_dir,
            model_identity,
            layout_fingerprint,
            max_bytes,
            min_tokens,
            min_prefill_seconds,
            min_seconds_per_gib: DEFAULT_MIN_SECONDS_PER_GIB,
            ttl_seconds,
            free_space_floor_bytes,
            free_space_floor_percent: DEFAULT_FREE_SPACE_FLOOR_PERCENT,
            idle_flush_seconds,
        })
    }
}

/// Handle returned by [`DiskPrefixStore::find_deeper`] identifying an indexed
/// on-disk checkpoint ready to stream in via [`DiskPrefixStore::load`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiskHit {
    id: u64,
    position: usize,
}

impl DiskHit {
    pub const fn id(self) -> u64 {
        self.id
    }

    pub const fn position(self) -> usize {
        self.position
    }
}

/// Decoded checkpoint loaded from SSD.
#[derive(Clone, Debug)]
pub struct LoadedDiskPrefix {
    pub position: usize,
    pub point: CachePoint,
    pub state: ExportedResumeState,
    pub method: ExportedMethodCheckpoint,
    pub payload_bytes: u64,
    pub load_ms: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FormatVersion {
    V1,
    V2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct ChunkMeta {
    hash: [u8; 32],
    byte_len: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ChunkRef {
    hash: [u8; 32],
    byte_len: u64,
    crc32: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct DiskEntryHeaderV1 {
    model_identity: [u8; 32],
    layout_fingerprint: [u8; 32],
    point: CachePoint,
    key: PrefixKey,
    method: ExportedMethodCheckpoint,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct DiskEntryHeaderV2 {
    model_identity: [u8; 32],
    layout_fingerprint: [u8; 32],
    point: CachePoint,
    key: PrefixKey,
    method: ExportedMethodCheckpoint,
    /// Full uncompressed payload size (inline manifest payload + all
    /// referenced content-addressed chunks), used for SSD reload cost pricing.
    logical_payload_bytes: u64,
    /// Estimated cold prefill time saved by this checkpoint in milliseconds
    /// (`0` when unpriced), persisted for value-aware eviction across restarts.
    saved_prefill_ms: u64,
    /// Deduplicated list of content-addressed KV super-blocks referenced by
    /// this checkpoint, enabling header-only indexing and refcounted GC.
    chunks: Vec<ChunkMeta>,
}

struct DiskIndexEntry {
    id: u64,
    version: FormatVersion,
    path: PathBuf,
    file_bytes: u64,
    logical_payload_bytes: u64,
    payload_offset: u64,
    payload_len: u64,
    payload_crc32: u32,
    chunks: Vec<ChunkMeta>,
    point: CachePoint,
    key: PrefixKey,
    method: ExportedMethodCheckpoint,
    compatibility: CheckpointCompatibility,
    saved_prefill_ms: u64,
    hits: u64,
    last_used_unix: u64,
    last_use: u64,
}

impl DiskIndexEntry {
    fn position(&self) -> usize {
        self.key.position()
    }
}

/// Header-only index of a checkpoint belonging to another `(model, layout)`
/// partition under the same global `base_dir`, so global disk caps, TTL, and
/// low-space eviction work across all models.
struct ForeignEntry {
    path: PathBuf,
    file_bytes: u64,
    chunks: Vec<ChunkMeta>,
    position: usize,
    saved_prefill_ms: u64,
    hits: u64,
    last_used_unix: u64,
}

#[derive(Default)]
struct ForeignPartition {
    entries: Vec<ForeignEntry>,
    chunks: HashMap<[u8; 32], (u64, usize)>,
    total_bytes: u64,
}

impl ForeignPartition {
    fn add_entry(&mut self, entry: ForeignEntry) {
        self.total_bytes = self.total_bytes.saturating_add(entry.file_bytes);
        for chunk in &entry.chunks {
            match self.chunks.get_mut(&chunk.hash) {
                Some((_, rc)) => *rc += 1,
                None => {
                    self.chunks.insert(chunk.hash, (chunk.byte_len, 1));
                    self.total_bytes = self.total_bytes.saturating_add(chunk.byte_len);
                }
            }
        }
        self.entries.push(entry);
    }

    fn unique_bytes(&self, entry: &ForeignEntry) -> u64 {
        let unique_chunks: u64 = entry
            .chunks
            .iter()
            .filter(|c| self.chunks.get(&c.hash).is_some_and(|&(_, rc)| rc == 1))
            .map(|c| c.byte_len)
            .sum();
        entry.file_bytes.saturating_add(unique_chunks)
    }

    fn remove_entry(&mut self, partition_dir: &Path, index: usize) -> u64 {
        let victim = self.entries.remove(index);
        let before = self.total_bytes;
        self.total_bytes = self.total_bytes.saturating_sub(victim.file_bytes);
        let _ = fs::remove_file(&victim.path);
        let mut orphan = Vec::new();
        for chunk in &victim.chunks {
            let remove = match self.chunks.get_mut(&chunk.hash) {
                Some((bytes, rc)) => {
                    *rc = rc.saturating_sub(1);
                    if *rc == 0 {
                        let byte_len = *bytes;
                        self.total_bytes = self.total_bytes.saturating_sub(byte_len);
                        true
                    } else {
                        false
                    }
                }
                None => false,
            };
            if remove {
                self.chunks.remove(&chunk.hash);
                orphan.push(chunk.hash);
            }
        }
        unlink_chunks(partition_dir, &orphan);
        if self.entries.is_empty() {
            let _ = fs::remove_dir(partition_dir.join(CHUNK_DIR));
            let _ = fs::remove_dir(partition_dir);
        }
        before.saturating_sub(self.total_bytes)
    }
}

/// Value-per-unique-byte eviction score with 7-day recency half-life so
/// high-value long prefixes reused on a daily (~24 h) cadence retain ~90.6%
/// of their score and are not displaced by cheap one-off prompts.
fn value_score(
    position: usize,
    saved_prefill_ms: u64,
    hits: u64,
    unique_bytes: u64,
    last_used_unix: u64,
    now_unix: u64,
) -> f64 {
    let age_secs = now_unix.saturating_sub(last_used_unix) as f64;
    let decay = 0.5_f64.powf(age_secs / RECENCY_HALF_LIFE_SECONDS);
    let saved_secs = if saved_prefill_ms > 0 {
        saved_prefill_ms as f64 / 1000.0
    } else {
        (position as f64).max(1.0) * 0.001
    };
    let bytes = unique_bytes.max(1) as f64;
    (saved_secs * (1.0 + hits as f64) * decay) / bytes
}

#[derive(Clone, Copy)]
struct EvictionPolicy {
    max_bytes: u64,
    ttl_seconds: u64,
    free_space_floor_bytes: u64,
    free_space_floor_percent: u8,
}

struct DiskIndex {
    entries: Vec<DiskIndexEntry>,
    /// Content-addressed chunk registry for the active partition:
    /// `hash -> (byte_len, refcount)`. `total_bytes` tracks
    /// `sum(entry.file_bytes) + sum(unique chunk bytes)` for the active
    /// partition.
    chunks: HashMap<[u8; 32], (u64, usize)>,
    /// Other `(model, layout)` partitions under `base_dir` for global cap,
    /// TTL, and low-disk-space enforcement.
    foreign: HashMap<PathBuf, ForeignPartition>,
    /// Keys currently queued/writing on the background checkpoint thread, so
    /// rapid consecutive calls deduplicate and obey `min_delta_tokens` before
    /// the first write finishes renaming.
    in_flight: Vec<(u64, PrefixKey, CheckpointCompatibility)>,
    total_bytes: u64,
    clock: u64,
    next_id: u64,
    write_seq: u64,
    /// Circuit-breaker set after `ENOSPC` / storage-full I/O errors.
    write_paused_until: Option<Instant>,
    /// Filesystem free-space probe (real `statvfs` in production, injectable
    /// in tests).
    volume_probe: VolumeSpaceProbe,
}

impl DiskIndex {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
            chunks: HashMap::new(),
            foreign: HashMap::new(),
            in_flight: Vec::new(),
            total_bytes: 0,
            clock: 0,
            next_id: 1,
            write_seq: 0,
            write_paused_until: None,
            volume_probe: Arc::new(volume_space),
        }
    }

    fn is_write_paused(&self) -> bool {
        self.write_paused_until
            .is_some_and(|until| Instant::now() < until)
    }

    fn global_total_bytes(&self) -> u64 {
        let foreign_bytes: u64 = self.foreign.values().map(|p| p.total_bytes).sum();
        self.total_bytes.saturating_add(foreign_bytes)
    }

    fn active_unique_bytes(&self, entry: &DiskIndexEntry) -> u64 {
        let unique_chunks: u64 = entry
            .chunks
            .iter()
            .filter(|c| self.chunks.get(&c.hash).is_some_and(|&(_, rc)| rc == 1))
            .map(|c| c.byte_len)
            .sum();
        entry.file_bytes.saturating_add(unique_chunks)
    }

    fn add_chunk_refs(&mut self, chunks: &[ChunkMeta]) {
        for chunk in chunks {
            match self.chunks.get_mut(&chunk.hash) {
                Some((_, rc)) => *rc += 1,
                None => {
                    self.chunks.insert(chunk.hash, (chunk.byte_len, 1));
                    self.total_bytes = self.total_bytes.saturating_add(chunk.byte_len);
                }
            }
        }
    }

    /// Decrement refcounts for `chunks`, returning hashes whose refcount hit 0
    /// so the caller can unlink them when safe.
    fn release_chunk_refs(&mut self, chunks: &[ChunkMeta]) -> Vec<[u8; 32]> {
        let mut unreferenced = Vec::new();
        for chunk in chunks {
            let remove = match self.chunks.get_mut(&chunk.hash) {
                Some((bytes, rc)) => {
                    *rc = rc.saturating_sub(1);
                    if *rc == 0 {
                        let byte_len = *bytes;
                        self.total_bytes = self.total_bytes.saturating_sub(byte_len);
                        true
                    } else {
                        false
                    }
                }
                None => false,
            };
            if remove {
                self.chunks.remove(&chunk.hash);
                unreferenced.push(chunk.hash);
            }
        }
        unreferenced
    }

    /// Returns true if an indexed or in-flight checkpoint already subsumes
    /// `key` (exact key match) or covers the same prefix lineage within
    /// `min_delta` tokens.
    fn covered_within_delta(
        &mut self,
        key: &PrefixKey,
        compatibility: CheckpointCompatibility,
        min_delta: usize,
    ) -> bool {
        let pos = key.position();
        if let Some(existing) = self.entries.iter_mut().find(|entry| {
            entry.key == *key && entry.compatibility.subsumes(compatibility)
        }) {
            self.clock = self.clock.saturating_add(1);
            existing.last_use = self.clock;
            existing.last_used_unix = now_unix_secs();
            return true;
        }
        if self.in_flight.iter().any(|(_, k, compat)| {
            k == key && compat.subsumes(compatibility)
        }) {
            return true;
        }
        if min_delta == 0 {
            return false;
        }
        let within_entries = self.entries.iter().any(|entry| {
            let epos = entry.key.position();
            epos <= pos
                && pos.saturating_sub(epos) < min_delta
                && entry.compatibility.subsumes(compatibility)
                && entry.key.is_prefix_of(key)
        });
        if within_entries {
            return true;
        }
        self.in_flight.iter().any(|(_, k, compat)| {
            let epos = k.position();
            epos <= pos
                && pos.saturating_sub(epos) < min_delta
                && compat.subsumes(compatibility)
                && k.is_prefix_of(key)
        })
    }

    fn record_written(
        &mut self,
        mut entry: DiskIndexEntry,
        root: &Path,
        policy: EvictionPolicy,
    ) {
        if let Some(prev_idx) = self.entries.iter().position(|e| e.path == entry.path) {
            let prev = self.entries.remove(prev_idx);
            self.total_bytes = self.total_bytes.saturating_sub(prev.file_bytes);
            let orphan = self.release_chunk_refs(&prev.chunks);
            if self.in_flight.is_empty() {
                unlink_chunks(root, &orphan);
            }
        }
        self.clock = self.clock.saturating_add(1);
        entry.id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        entry.last_use = self.clock;
        if entry.last_used_unix == 0 {
            entry.last_used_unix = now_unix_secs();
        }
        self.total_bytes = self.total_bytes.saturating_add(entry.file_bytes);
        self.add_chunk_refs(&entry.chunks);
        self.entries.push(entry);
        self.enforce_budget(root, policy, now_unix_secs());
    }

    fn remove_by_id(&mut self, id: u64, root: &Path) -> Option<PathBuf> {
        let idx = self.entries.iter().position(|e| e.id == id)?;
        let removed = self.entries.remove(idx);
        self.total_bytes = self.total_bytes.saturating_sub(removed.file_bytes);
        let orphan = self.release_chunk_refs(&removed.chunks);
        if self.in_flight.is_empty() {
            unlink_chunks(root, &orphan);
        }
        Some(removed.path)
    }

    fn evict_active_idx(&mut self, root: &Path, idx: usize) -> u64 {
        let before = self.total_bytes;
        let victim = self.entries.remove(idx);
        self.total_bytes = self.total_bytes.saturating_sub(victim.file_bytes);
        let _ = fs::remove_file(&victim.path);
        let orphan = self.release_chunk_refs(&victim.chunks);
        if self.in_flight.is_empty() {
            unlink_chunks(root, &orphan);
        }
        before.saturating_sub(self.total_bytes)
    }

    /// Sweep entries across active and foreign partitions older than
    /// `ttl_seconds`. Returns total bytes reclaimed.
    fn sweep_expired(&mut self, root: &Path, ttl_seconds: u64, now_unix: u64) -> u64 {
        if ttl_seconds == 0 {
            return 0;
        }
        let mut reclaimed = 0u64;
        let mut idx = 0;
        while idx < self.entries.len() {
            if now_unix.saturating_sub(self.entries[idx].last_used_unix) > ttl_seconds {
                reclaimed = reclaimed.saturating_add(self.evict_active_idx(root, idx));
            } else {
                idx += 1;
            }
        }
        let foreign_dirs: Vec<PathBuf> = self.foreign.keys().cloned().collect();
        for dir in foreign_dirs {
            let empty = if let Some(part) = self.foreign.get_mut(&dir) {
                let mut fidx = 0;
                while fidx < part.entries.len() {
                    if now_unix.saturating_sub(part.entries[fidx].last_used_unix) > ttl_seconds {
                        reclaimed = reclaimed.saturating_add(part.remove_entry(&dir, fidx));
                    } else {
                        fidx += 1;
                    }
                }
                part.entries.is_empty()
            } else {
                false
            };
            if empty {
                self.foreign.remove(&dir);
            }
        }
        reclaimed
    }

    /// Pick one victim globally across active and foreign partitions:
    /// 1. Superseded linear `Terminal` ancestor in the active partition,
    /// 2. Otherwise the entry with the lowest [`value_score`] (tie-breaking on
    ///    oldest `last_used_unix`, then oldest `last_use`).
    fn evict_one_global(&mut self, root: &Path, now_unix: u64) -> Option<u64> {
        // Priority 1: superseded linear `Terminal` ancestor in the active partition.
        let mut superseded: Option<(usize, u64, u64)> = None;
        for (i, entry) in self.entries.iter().enumerate() {
            if entry.point != CachePoint::Terminal {
                continue;
            }
            let pos = entry.position();
            let has_deeper_terminal = self.entries.iter().enumerate().any(|(j, other)| {
                i != j
                    && other.point == CachePoint::Terminal
                    && other.position() > pos
                    && other.compatibility.subsumes(entry.compatibility)
                    && entry.key.is_prefix_of(&other.key)
            });
            if has_deeper_terminal {
                let key = (entry.last_used_unix, entry.last_use);
                if superseded.is_none_or(|(_, u, c)| key < (u, c)) {
                    superseded = Some((i, entry.last_used_unix, entry.last_use));
                }
            }
        }
        if let Some((idx, _, _)) = superseded {
            return Some(self.evict_active_idx(root, idx));
        }

        // Priority 2: lowest value-per-unique-byte across active + foreign partitions.
        enum Victim {
            Active(usize),
            Foreign(PathBuf, usize),
        }
        let mut best: Option<(f64, u64, u64, Victim)> = None;
        for (idx, entry) in self.entries.iter().enumerate() {
            let unique = self.active_unique_bytes(entry);
            let score = value_score(
                entry.position(),
                entry.saved_prefill_ms,
                entry.hits,
                unique,
                entry.last_used_unix,
                now_unix,
            );
            let cand = (score, entry.last_used_unix, entry.last_use);
            let is_worse = best.as_ref().is_none_or(|(bs, bu, bc, _)| {
                cand.0
                    .total_cmp(bs)
                    .then(cand.1.cmp(bu))
                    .then(cand.2.cmp(bc))
                    .is_lt()
            });
            if is_worse {
                best = Some((cand.0, cand.1, cand.2, Victim::Active(idx)));
            }
        }
        for (dir, part) in &self.foreign {
            for (idx, entry) in part.entries.iter().enumerate() {
                let unique = part.unique_bytes(entry);
                let score = value_score(
                    entry.position,
                    entry.saved_prefill_ms,
                    entry.hits,
                    unique,
                    entry.last_used_unix,
                    now_unix,
                );
                let cand = (score, entry.last_used_unix, 0u64);
                let is_worse = best.as_ref().is_none_or(|(bs, bu, bc, _)| {
                    cand.0
                        .total_cmp(bs)
                        .then(cand.1.cmp(bu))
                        .then(cand.2.cmp(bc))
                        .is_lt()
                });
                if is_worse {
                    best = Some((cand.0, cand.1, cand.2, Victim::Foreign(dir.clone(), idx)));
                }
            }
        }
        match best {
            Some((_, _, _, Victim::Active(idx))) => Some(self.evict_active_idx(root, idx)),
            Some((_, _, _, Victim::Foreign(dir, idx))) => {
                let reclaimed = if let Some(part) = self.foreign.get_mut(&dir) {
                    let r = part.remove_entry(&dir, idx);
                    if part.entries.is_empty() {
                        self.foreign.remove(&dir);
                    }
                    r
                } else {
                    0
                };
                Some(reclaimed)
            }
            None => None,
        }
    }

    fn enforce_budget(&mut self, root: &Path, policy: EvictionPolicy, now_unix: u64) {
        let _ = self.sweep_expired(root, policy.ttl_seconds, now_unix);
        while self.global_total_bytes() > policy.max_bytes {
            if self.evict_one_global(root, now_unix).is_none() {
                break;
            }
        }
    }

    /// Verify live volume free space remains above the configured reserve
    /// floor after writing `needed_bytes`, proactively evicting lowest-value
    /// entries globally if free space is tight. Returns `false` if free space
    /// still cannot satisfy the reserve floor (caller must skip the write).
    fn ensure_free_space(
        &mut self,
        base_dir: &Path,
        root: &Path,
        policy: EvictionPolicy,
        needed_bytes: u64,
        now_unix: u64,
    ) -> bool {
        if self.is_write_paused() {
            return false;
        }
        if policy.free_space_floor_bytes == 0 && policy.free_space_floor_percent == 0 {
            return true;
        }
        let Some((avail, total)) = (self.volume_probe)(base_dir) else {
            return true;
        };
        let pct_floor = total
            .saturating_mul(u64::from(policy.free_space_floor_percent))
            / 100;
        let reserve = policy.free_space_floor_bytes.max(pct_floor);
        let required = reserve.saturating_add(needed_bytes);
        if avail >= required {
            return true;
        }
        // If the volume is already above its OS safety reserve, do not wipe
        // healthy cached entries for a write that still wouldn't fit even if
        // the entire cache were cleared.
        if avail >= reserve && avail.saturating_add(self.global_total_bytes()) < required {
            tracing::warn!(
                avail_mib = format_args!("{:.1}", avail as f64 / (1024.0 * 1024.0)),
                reserve_mib = format_args!("{:.1}", reserve as f64 / (1024.0 * 1024.0)),
                needed_mib = format_args!("{:.1}", needed_bytes as f64 / (1024.0 * 1024.0)),
                "skipping persistent prefix checkpoint write: would breach free-space reserve floor"
            );
            return false;
        }
        let shortfall = required.saturating_sub(avail);
        let mut reclaimed = self.sweep_expired(root, policy.ttl_seconds, now_unix);
        while reclaimed < shortfall {
            let Some(freed) = self.evict_one_global(root, now_unix) else {
                break;
            };
            reclaimed = reclaimed.saturating_add(freed);
        }
        let fits = avail.saturating_add(reclaimed) >= required;
        if !fits {
            tracing::warn!(
                avail_mib = format_args!("{:.1}", avail as f64 / (1024.0 * 1024.0)),
                reserve_mib = format_args!("{:.1}", reserve as f64 / (1024.0 * 1024.0)),
                needed_mib = format_args!("{:.1}", needed_bytes as f64 / (1024.0 * 1024.0)),
                reclaimed_mib = format_args!("{:.1}", reclaimed as f64 / (1024.0 * 1024.0)),
                "skipping persistent prefix checkpoint write: volume free space below reserve floor"
            );
        }
        fits
    }

    /// Trip the write circuit-breaker after an `ENOSPC` / storage-full I/O
    /// error and trim half of the cached bytes to relieve pressure.
    fn trip_enospc_breaker(&mut self, root: &Path, now_unix: u64) {
        self.write_paused_until = Some(Instant::now() + ENOSPC_COOLDOWN);
        let target = self.global_total_bytes() / 2;
        while self.global_total_bytes() > target {
            if self.evict_one_global(root, now_unix).is_none() {
                break;
            }
        }
        tracing::warn!(
            cooldown_secs = ENOSPC_COOLDOWN.as_secs(),
            remaining_mib = format_args!("{:.1}", self.global_total_bytes() as f64 / (1024.0 * 1024.0)),
            "persistent prefix cache hit storage-full error; trimmed cache and paused writes"
        );
    }
}

fn chunk_path(root: &Path, hash: &[u8; 32]) -> PathBuf {
    root.join(CHUNK_DIR)
        .join(format!("{}.{CHUNK_EXTENSION}", hex_prefix(hash, 32)))
}

fn unlink_chunks(root: &Path, hashes: &[[u8; 32]]) {
    for hash in hashes {
        let _ = fs::remove_file(chunk_path(root, hash));
    }
}

struct WriteJob {
    seq: u64,
    base_dir: PathBuf,
    root: PathBuf,
    model_identity: [u8; 32],
    layout_fingerprint: [u8; 32],
    point: CachePoint,
    key: PrefixKey,
    method: ExportedMethodCheckpoint,
    compatibility: CheckpointCompatibility,
    exported_state: ExportedResumeState,
    saved_prefill_ms: u64,
    hits: u64,
    policy: EvictionPolicy,
    started: Instant,
}

struct AsyncWriter {
    tx: Option<SyncSender<WriteJob>>,
    handle: Option<JoinHandle<()>>,
}

impl Drop for AsyncWriter {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

struct SplitDomain {
    start: usize,
    row_count: usize,
    plane_row_bytes: Vec<usize>,
    chunks: Vec<ChunkRef>,
    tail_planes: Vec<Vec<u8>>,
}

struct SplitCheckpoint {
    layout_fingerprint: [u8; 32],
    position: usize,
    history_start: usize,
    tape: usize,
    domains: Vec<SplitDomain>,
    has_bank: bool,
}

struct ChunkWriteStats {
    manifest_bytes: u64,
    payload_offset: u64,
    payload_len: u64,
    payload_crc32: u32,
    logical_payload_bytes: u64,
    unique_chunks: Vec<ChunkMeta>,
    new_chunk_bytes_written: u64,
    reused_chunk_bytes: u64,
}

fn hash_chunk_bytes(partition: Option<&str>, plane_row_bytes: &[usize], bytes: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"magnitude-kv-chunk-v2");
    match partition {
        None => hasher.update([0u8]),
        Some(salt) => {
            hasher.update([1u8]);
            hasher.update((salt.len() as u64).to_le_bytes());
            hasher.update(salt.as_bytes());
        }
    }
    hasher.update((CHUNK_ROWS as u64).to_le_bytes());
    hasher.update((plane_row_bytes.len() as u32).to_le_bytes());
    for &rb in plane_row_bytes {
        hasher.update((rb as u64).to_le_bytes());
    }
    hasher.update(bytes);
    hasher.finalize().into()
}

/// Split an [`ExportedCheckpoint`] into immutable `CHUNK_ROWS`-row
/// content-addressed super-blocks (written once to `<root>/chunks/`) plus
/// inline `< CHUNK_ROWS` tail rows and recurrent bank.
#[allow(clippy::too_many_arguments)]
fn split_and_persist_checkpoint(
    root: &Path,
    seq: u64,
    partition: Option<&str>,
    ckpt: &ExportedCheckpoint,
    unique_chunks: &mut Vec<ChunkMeta>,
    seen_chunks: &mut HashSet<[u8; 32]>,
    new_chunk_bytes: &mut u64,
    reused_chunk_bytes: &mut u64,
    chunk_counter: &mut u64,
) -> io::Result<SplitCheckpoint> {
    let chunks_dir = root.join(CHUNK_DIR);
    let mut split_domains = Vec::with_capacity(ckpt.domains.len());
    for domain in &ckpt.domains {
        let can_chunk = domain.row_count >= CHUNK_ROWS
            && !domain.planes.is_empty()
            && domain
                .planes
                .iter()
                .all(|p| p.len().is_multiple_of(domain.row_count));
        if !can_chunk {
            let plane_row_bytes = if domain.row_count > 0 {
                domain
                    .planes
                    .iter()
                    .map(|p| p.len() / domain.row_count)
                    .collect()
            } else {
                vec![0; domain.planes.len()]
            };
            split_domains.push(SplitDomain {
                start: domain.start,
                row_count: domain.row_count,
                plane_row_bytes,
                chunks: Vec::new(),
                tail_planes: domain.planes.clone(),
            });
            continue;
        }
        fs::create_dir_all(&chunks_dir)?;
        let plane_row_bytes: Vec<usize> = domain
            .planes
            .iter()
            .map(|p| p.len() / domain.row_count)
            .collect();
        let num_chunks = domain.row_count / CHUNK_ROWS;
        let chunked_rows = num_chunks * CHUNK_ROWS;
        let superblock_bytes: usize = plane_row_bytes
            .iter()
            .try_fold(0usize, |acc, &rb| acc.checked_add(rb.checked_mul(CHUNK_ROWS)?))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "chunk size overflow"))?;
        let mut chunk_refs = Vec::with_capacity(num_chunks);
        let mut buf = Vec::with_capacity(superblock_bytes);
        for c in 0..num_chunks {
            buf.clear();
            let row_start = c * CHUNK_ROWS;
            let row_end = row_start + CHUNK_ROWS;
            for (plane, &rb) in domain.planes.iter().zip(&plane_row_bytes) {
                buf.extend_from_slice(&plane[row_start * rb..row_end * rb]);
            }
            let hash = hash_chunk_bytes(partition, &plane_row_bytes, &buf);
            let byte_len = buf.len() as u64;
            let chunk_crc = crc32(&buf);
            let dst = chunk_path(root, &hash);
            let already_on_disk = fs::metadata(&dst).is_ok_and(|m| m.len() == byte_len);
            if already_on_disk {
                if seen_chunks.insert(hash) {
                    unique_chunks.push(ChunkMeta { hash, byte_len });
                    *reused_chunk_bytes = reused_chunk_bytes.saturating_add(byte_len);
                }
            } else {
                *chunk_counter = chunk_counter.saturating_add(1);
                let tmp = chunks_dir.join(format!(
                    "{}.tmp.{}.{}.{}",
                    hex_prefix(&hash, 16),
                    std::process::id(),
                    seq,
                    *chunk_counter
                ));
                let write_res = (|| -> io::Result<()> {
                    let mut file = File::create(&tmp)?;
                    disable_page_cache(&file);
                    file.write_all(&buf)?;
                    file.flush()?;
                    Ok(())
                })();
                if let Err(err) = write_res {
                    let _ = fs::remove_file(&tmp);
                    return Err(err);
                }
                if let Err(err) = fs::rename(&tmp, &dst) {
                    let _ = fs::remove_file(&tmp);
                    return Err(err);
                }
                if seen_chunks.insert(hash) {
                    unique_chunks.push(ChunkMeta { hash, byte_len });
                    *new_chunk_bytes = new_chunk_bytes.saturating_add(byte_len);
                }
            }
            chunk_refs.push(ChunkRef {
                hash,
                byte_len,
                crc32: chunk_crc,
            });
        }
        let tail_planes = domain
            .planes
            .iter()
            .zip(&plane_row_bytes)
            .map(|(plane, &rb)| plane[chunked_rows * rb..].to_vec())
            .collect();
        split_domains.push(SplitDomain {
            start: domain.start,
            row_count: domain.row_count,
            plane_row_bytes,
            chunks: chunk_refs,
            tail_planes,
        });
    }
    Ok(SplitCheckpoint {
        layout_fingerprint: ckpt.layout_fingerprint,
        position: ckpt.position,
        history_start: ckpt.history_start,
        tape: ckpt.tape,
        domains: split_domains,
        has_bank: ckpt.bank.is_some(),
    })
}

fn write_split_checkpoint_payload<W: Write>(
    writer: &mut W,
    split: &SplitCheckpoint,
    bank: &Option<Vec<Vec<u8>>>,
) -> io::Result<()> {
    writer.write_all(&split.layout_fingerprint)?;
    writer.write_all(&(split.position as u64).to_le_bytes())?;
    writer.write_all(&(split.history_start as u64).to_le_bytes())?;
    writer.write_all(&(split.tape as u64).to_le_bytes())?;
    let domain_count = u32::try_from(split.domains.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "domain count overflow"))?;
    writer.write_all(&domain_count.to_le_bytes())?;
    for domain in &split.domains {
        writer.write_all(&(domain.start as u64).to_le_bytes())?;
        writer.write_all(&(domain.row_count as u64).to_le_bytes())?;
        let plane_count = u32::try_from(domain.tail_planes.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "plane count overflow"))?;
        writer.write_all(&plane_count.to_le_bytes())?;
        for &rb in &domain.plane_row_bytes {
            writer.write_all(&(rb as u64).to_le_bytes())?;
        }
        let chunk_count = u32::try_from(domain.chunks.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "chunk count overflow"))?;
        writer.write_all(&chunk_count.to_le_bytes())?;
        for cref in &domain.chunks {
            writer.write_all(&cref.hash)?;
            writer.write_all(&cref.byte_len.to_le_bytes())?;
            writer.write_all(&cref.crc32.to_le_bytes())?;
        }
        for tail in &domain.tail_planes {
            writer.write_all(&(tail.len() as u64).to_le_bytes())?;
            writer.write_all(tail)?;
        }
    }
    match (split.has_bank, bank) {
        (true, Some(components)) => {
            writer.write_all(&[1u8])?;
            let comp_count = u32::try_from(components.len())
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "bank count overflow"))?;
            writer.write_all(&comp_count.to_le_bytes())?;
            for comp in components {
                writer.write_all(&(comp.len() as u64).to_le_bytes())?;
                writer.write_all(comp)?;
            }
        }
        _ => writer.write_all(&[0u8])?,
    }
    Ok(())
}

fn read_u32_le<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64_le<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_usize_le<R: Read>(r: &mut R) -> io::Result<usize> {
    usize::try_from(read_u64_le(r)?)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "usize overflow"))
}

fn read_v2_checkpoint_payload<R: Read>(
    reader: &mut R,
    root: &Path,
    remaining_inline: &mut u64,
) -> Result<ExportedCheckpoint, String> {
    let io_err = |e: io::Error| e.to_string();
    let mut layout_fingerprint = [0u8; 32];
    reader.read_exact(&mut layout_fingerprint).map_err(io_err)?;
    let position = read_usize_le(reader).map_err(io_err)?;
    let history_start = read_usize_le(reader).map_err(io_err)?;
    let tape = read_usize_le(reader).map_err(io_err)?;
    let domain_count = read_u32_le(reader).map_err(io_err)? as usize;
    let mut domains = Vec::with_capacity(domain_count.min(64));
    let mut chunk_buf = Vec::new();
    for _ in 0..domain_count {
        let start = read_usize_le(reader).map_err(io_err)?;
        let row_count = read_usize_le(reader).map_err(io_err)?;
        let plane_count = read_u32_le(reader).map_err(io_err)? as usize;
        let mut plane_row_bytes = Vec::with_capacity(plane_count.min(256));
        for _ in 0..plane_count {
            plane_row_bytes.push(read_usize_le(reader).map_err(io_err)?);
        }
        let chunk_count = read_u32_le(reader).map_err(io_err)? as usize;
        let mut chunk_refs = Vec::with_capacity(chunk_count.min(1024));
        for _ in 0..chunk_count {
            let mut hash = [0u8; 32];
            reader.read_exact(&mut hash).map_err(io_err)?;
            let byte_len = read_u64_le(reader).map_err(io_err)?;
            let expected_crc = read_u32_le(reader).map_err(io_err)?;
            chunk_refs.push(ChunkRef {
                hash,
                byte_len,
                crc32: expected_crc,
            });
        }
        let mut planes: Vec<Vec<u8>> = if chunk_refs.is_empty() {
            Vec::with_capacity(plane_count.min(256))
        } else {
            let mut out = Vec::with_capacity(plane_count.min(256));
            for &rb in &plane_row_bytes {
                let cap = row_count
                    .checked_mul(rb)
                    .ok_or("reconstructed plane length overflow")?;
                out.push(Vec::with_capacity(cap));
            }
            out
        };
        if !chunk_refs.is_empty() {
            let expected_superblock: u64 = plane_row_bytes
                .iter()
                .try_fold(0u64, |acc, &rb| {
                    acc.checked_add((rb as u64).checked_mul(CHUNK_ROWS as u64)?)
                })
                .ok_or("superblock byte length overflow")?;
            for cref in &chunk_refs {
                if cref.byte_len != expected_superblock {
                    return Err(format!(
                        "chunk {} length {} differs from expected {expected_superblock}",
                        hex_prefix(&cref.hash, 8),
                        cref.byte_len
                    ));
                }
                let cpath = chunk_path(root, &cref.hash);
                let mut file =
                    File::open(&cpath).map_err(|e| format!("open chunk {}: {e}", cpath.display()))?;
                disable_page_cache(&file);
                let len = usize::try_from(cref.byte_len).map_err(|_| "chunk length exceeds usize")?;
                chunk_buf.resize(len, 0);
                file.read_exact(&mut chunk_buf)
                    .map_err(|e| format!("read chunk {}: {e}", cpath.display()))?;
                let actual_crc = crc32(&chunk_buf);
                if actual_crc != cref.crc32 {
                    return Err(format!(
                        "chunk {} CRC-32 mismatch (got {actual_crc:#010x}, expected {:#010x})",
                        hex_prefix(&cref.hash, 8),
                        cref.crc32
                    ));
                }
                let mut offset = 0usize;
                for (plane, &rb) in planes.iter_mut().zip(&plane_row_bytes) {
                    let slice_len = CHUNK_ROWS * rb;
                    plane.extend_from_slice(&chunk_buf[offset..offset + slice_len]);
                    offset += slice_len;
                }
            }
        }
        for p_idx in 0..plane_count {
            let tail_len = read_u64_le(reader).map_err(io_err)?;
            if tail_len > *remaining_inline {
                return Err("inline tail exceeds manifest payload length".into());
            }
            *remaining_inline -= tail_len;
            let tail_usize = usize::try_from(tail_len).map_err(|_| "tail length exceeds usize")?;
            if chunk_refs.is_empty() {
                let mut data = vec![0u8; tail_usize];
                reader.read_exact(&mut data).map_err(io_err)?;
                planes.push(data);
            } else {
                let start_len = planes[p_idx].len();
                planes[p_idx].resize(start_len + tail_usize, 0);
                reader
                    .read_exact(&mut planes[p_idx][start_len..])
                    .map_err(io_err)?;
            }
        }
        domains.push(ExportedHistoryDomain {
            start,
            row_count,
            planes,
        });
    }
    let mut bank_flag = [0u8; 1];
    reader.read_exact(&mut bank_flag).map_err(io_err)?;
    let bank = match bank_flag[0] {
        0 => None,
        1 => {
            let comp_count = read_u32_le(reader).map_err(io_err)? as usize;
            let mut comps = Vec::with_capacity(comp_count.min(256));
            for _ in 0..comp_count {
                let len = read_u64_le(reader).map_err(io_err)?;
                if len > *remaining_inline {
                    return Err("bank component exceeds manifest payload length".into());
                }
                *remaining_inline -= len;
                let len_usize = usize::try_from(len).map_err(|_| "bank length exceeds usize")?;
                let mut data = vec![0u8; len_usize];
                reader.read_exact(&mut data).map_err(io_err)?;
                comps.push(data);
            }
            Some(comps)
        }
        _ => return Err("invalid bank flag in v2 checkpoint".into()),
    };
    Ok(ExportedCheckpoint {
        layout_fingerprint,
        position,
        history_start,
        tape,
        domains,
        bank,
    })
}

fn read_v2_resume_state<R: Read>(
    reader: &mut R,
    root: &Path,
    payload_len: u64,
) -> Result<ExportedResumeState, String> {
    let io_err = |e: io::Error| e.to_string();
    let mut magic = [0u8; 8];
    reader.read_exact(&mut magic).map_err(io_err)?;
    if &magic != RESUME_V2_MAGIC {
        return Err("invalid v2 resume payload magic".into());
    }
    let mut remaining = payload_len;
    let target = read_v2_checkpoint_payload(reader, root, &mut remaining)?;
    let mut flag = [0u8; 1];
    reader.read_exact(&mut flag).map_err(io_err)?;
    let head = match flag[0] {
        0 => None,
        1 => Some(read_v2_checkpoint_payload(reader, root, &mut remaining)?),
        _ => return Err("invalid head flag in v2 resume payload".into()),
    };
    reader.read_exact(&mut flag).map_err(io_err)?;
    let boundary = match flag[0] {
        0 => None,
        1 => {
            let len = read_u64_le(reader).map_err(io_err)?;
            if len > remaining {
                return Err("boundary exceeds manifest payload length".into());
            }
            let _ = remaining.saturating_sub(len);
            let len_usize = usize::try_from(len).map_err(|_| "boundary length exceeds usize")?;
            let mut bytes = vec![0u8; len_usize];
            reader.read_exact(&mut bytes).map_err(io_err)?;
            Some(bytes)
        }
        _ => return Err("invalid boundary flag in v2 resume payload".into()),
    };
    let tok_len = read_usize_le(reader).map_err(io_err)?;
    if tok_len != target.position {
        return Err(format!(
            "v2 resume token count {tok_len} differs from target position {}",
            target.position
        ));
    }
    let mut tokens = Vec::with_capacity(tok_len.min(1 << 20));
    for _ in 0..tok_len {
        tokens.push(TokenId(read_u32_le(reader).map_err(io_err)?));
    }
    Ok(ExportedResumeState {
        target,
        head,
        boundary,
        tokens,
    })
}

enum WriteFailure {
    StorageFull(String),
    Other(String),
}

impl WriteFailure {
    fn from_io(context: &str, err: io::Error) -> Self {
        let msg = format!("{context}: {err}");
        if is_storage_full_error(&err) {
            Self::StorageFull(msg)
        } else {
            Self::Other(msg)
        }
    }

    fn into_message(self) -> String {
        match self {
            Self::StorageFull(m) | Self::Other(m) => m,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn write_v2_checkpoint_file(
    root: &Path,
    seq: u64,
    tmp_path: &Path,
    model_identity: [u8; 32],
    layout_fingerprint: [u8; 32],
    point: CachePoint,
    key: &PrefixKey,
    method: &ExportedMethodCheckpoint,
    exported_state: &ExportedResumeState,
    saved_prefill_ms: u64,
) -> Result<Option<ChunkWriteStats>, WriteFailure> {
    let logical_payload_bytes = exported_state.payload_bytes();
    let mut unique_chunks = Vec::new();
    let mut seen_chunks = HashSet::new();
    let mut new_chunk_bytes_written = 0u64;
    let mut reused_chunk_bytes = 0u64;
    let mut chunk_counter = 0u64;

    let target_split = split_and_persist_checkpoint(
        root,
        seq,
        key.partition(),
        &exported_state.target,
        &mut unique_chunks,
        &mut seen_chunks,
        &mut new_chunk_bytes_written,
        &mut reused_chunk_bytes,
        &mut chunk_counter,
    )
    .map_err(|e| WriteFailure::from_io("persisting target KV chunks", e))?;
    let head_split = match &exported_state.head {
        Some(head) => Some(
            split_and_persist_checkpoint(
                root,
                seq,
                key.partition(),
                head,
                &mut unique_chunks,
                &mut seen_chunks,
                &mut new_chunk_bytes_written,
                &mut reused_chunk_bytes,
                &mut chunk_counter,
            )
            .map_err(|e| WriteFailure::from_io("persisting head KV chunks", e))?,
        ),
        None => None,
    };

    let header = DiskEntryHeaderV2 {
        model_identity,
        layout_fingerprint,
        point,
        key: key.clone(),
        method: method.clone(),
        logical_payload_bytes,
        saved_prefill_ms,
        chunks: unique_chunks.clone(),
    };
    let header_bytes = postcard::to_allocvec(&header)
        .map_err(|e| WriteFailure::Other(format!("header encode: {e}")))?;
    let header_len = header_bytes.len() as u64;
    if header_len > MAX_HEADER_BYTES {
        return Ok(None);
    }
    let header_crc32 = crc32(&header_bytes);

    let (payload_len, payload_crc32) = (|| -> io::Result<(u64, u32)> {
        let file = File::create(tmp_path)?;
        disable_page_cache(&file);
        let mut writer = BufWriter::with_capacity(IO_BUF_BYTES, file);
        writer.write_all(&[0u8; PREAMBLE_BYTES as usize])?;
        writer.write_all(&header_bytes)?;
        let mut crc_writer = Crc32Writer::new(&mut writer);
        crc_writer.write_all(RESUME_V2_MAGIC)?;
        write_split_checkpoint_payload(&mut crc_writer, &target_split, &exported_state.target.bank)?;
        match (&head_split, &exported_state.head) {
            (Some(hs), Some(h)) => {
                crc_writer.write_all(&[1u8])?;
                write_split_checkpoint_payload(&mut crc_writer, hs, &h.bank)?;
            }
            _ => crc_writer.write_all(&[0u8])?,
        }
        match &exported_state.boundary {
            None => crc_writer.write_all(&[0u8])?,
            Some(bytes) => {
                crc_writer.write_all(&[1u8])?;
                crc_writer.write_all(&(bytes.len() as u64).to_le_bytes())?;
                crc_writer.write_all(bytes)?;
            }
        }
        crc_writer.write_all(&(exported_state.tokens.len() as u64).to_le_bytes())?;
        for token in &exported_state.tokens {
            crc_writer.write_all(&token.0.to_le_bytes())?;
        }
        let payload_len = crc_writer.bytes_written;
        let payload_crc32 = crc_writer.finish();
        writer.flush()?;
        let mut file = writer.into_inner().map_err(|e| e.into_error())?;
        file.seek(SeekFrom::Start(0))?;
        let mut preamble = [0u8; PREAMBLE_BYTES as usize];
        preamble[0..8].copy_from_slice(FILE_MAGIC_V2);
        preamble[8..16].copy_from_slice(&header_len.to_le_bytes());
        preamble[16..24].copy_from_slice(&payload_len.to_le_bytes());
        preamble[24..28].copy_from_slice(&header_crc32.to_le_bytes());
        preamble[28..32].copy_from_slice(&payload_crc32.to_le_bytes());
        file.write_all(&preamble)?;
        file.flush()?;
        Ok((payload_len, payload_crc32))
    })()
    .map_err(|e| WriteFailure::from_io(&format!("writing {}", tmp_path.display()), e))?;

    let manifest_bytes = PREAMBLE_BYTES + header_len + payload_len;
    Ok(Some(ChunkWriteStats {
        manifest_bytes,
        payload_offset: PREAMBLE_BYTES + header_len,
        payload_len,
        payload_crc32,
        logical_payload_bytes,
        unique_chunks,
        new_chunk_bytes_written,
        reused_chunk_bytes,
    }))
}

fn finish_write_job(job: WriteJob, index: &Mutex<DiskIndex>) {
    let position = job.key.position();
    let needed_bytes = job.exported_state.payload_bytes().saturating_add(4096);
    {
        let mut guard = index.lock().expect("disk prefix index lock poisoned");
        let ok = guard.ensure_free_space(
            &job.base_dir,
            &job.root,
            job.policy,
            needed_bytes,
            now_unix_secs(),
        );
        if !ok {
            guard.in_flight.retain(|(seq, _, _)| *seq != job.seq);
            return;
        }
    }
    let stem_header = DiskEntryHeaderV1 {
        model_identity: job.model_identity,
        layout_fingerprint: job.layout_fingerprint,
        point: job.point,
        key: job.key.clone(),
        method: job.method.clone(),
    };
    let stem_bytes = match postcard::to_allocvec(&stem_header) {
        Ok(b) => b,
        Err(err) => {
            let mut guard = index.lock().expect("disk prefix index lock poisoned");
            guard.in_flight.retain(|(seq, _, _)| *seq != job.seq);
            tracing::warn!(position, reason = %err, "failed to encode checkpoint stem");
            return;
        }
    };
    let file_stem = entry_file_stem(&job.model_identity, &job.layout_fingerprint, &stem_bytes);
    let final_path = job.root.join(format!("{file_stem}.{FILE_EXTENSION}"));
    let tmp_path = job.root.join(format!(
        "{file_stem}.tmp.{}.{}",
        std::process::id(),
        job.seq
    ));

    let outcome = write_v2_checkpoint_file(
        &job.root,
        job.seq,
        &tmp_path,
        job.model_identity,
        job.layout_fingerprint,
        job.point,
        &job.key,
        &job.method,
        &job.exported_state,
        job.saved_prefill_ms,
    )
    .and_then(|opt| match opt {
        None => Ok(None),
        Some(stats) => {
            let entry_chunk_bytes: u64 = stats.unique_chunks.iter().map(|c| c.byte_len).sum();
            if stats.manifest_bytes.saturating_add(entry_chunk_bytes) > job.policy.max_bytes {
                let _ = fs::remove_file(&tmp_path);
                return Ok(None);
            }
            fs::rename(&tmp_path, &final_path).map_err(|error| {
                let _ = fs::remove_file(&tmp_path);
                WriteFailure::from_io(&format!("renaming to {}", final_path.display()), error)
            })?;
            Ok(Some(stats))
        }
    });

    let mut guard = index.lock().expect("disk prefix index lock poisoned");
    guard.in_flight.retain(|(seq, _, _)| *seq != job.seq);
    match outcome {
        Ok(Some(stats)) => {
            let written_mib =
                (stats.manifest_bytes + stats.new_chunk_bytes_written) as f64 / (1024.0 * 1024.0);
            let reused_mib = stats.reused_chunk_bytes as f64 / (1024.0 * 1024.0);
            let total_chunks = stats.unique_chunks.len();
            let now_unix = now_unix_secs();
            guard.record_written(
                DiskIndexEntry {
                    id: 0,
                    version: FormatVersion::V2,
                    path: final_path,
                    file_bytes: stats.manifest_bytes,
                    logical_payload_bytes: stats.logical_payload_bytes,
                    payload_offset: stats.payload_offset,
                    payload_len: stats.payload_len,
                    payload_crc32: stats.payload_crc32,
                    chunks: stats.unique_chunks,
                    point: job.point,
                    key: job.key,
                    method: job.method,
                    compatibility: job.compatibility,
                    saved_prefill_ms: job.saved_prefill_ms,
                    hits: job.hits,
                    last_used_unix: now_unix,
                    last_use: 0,
                },
                &job.root,
                job.policy,
            );
            let entries = guard.entries.len();
            let store_mib = guard.global_total_bytes() as f64 / (1024.0 * 1024.0);
            drop(guard);
            let save_ms = job.started.elapsed().as_secs_f64() * 1000.0;
            tracing::info!(
                position,
                written_mib = format_args!("{written_mib:.1}"),
                reused_mib = format_args!("{reused_mib:.1}"),
                chunks = total_chunks,
                store_mib = format_args!("{store_mib:.1}"),
                save_ms = format_args!("{save_ms:.2}"),
                entries,
                "saved persistent prefix checkpoint to SSD"
            );
        }
        Ok(None) => {}
        Err(WriteFailure::StorageFull(reason)) => {
            let _ = fs::remove_file(&tmp_path);
            guard.trip_enospc_breaker(&job.root, now_unix_secs());
            drop(guard);
            tracing::warn!(
                position,
                reason,
                "persistent prefix checkpoint hit storage-full error"
            );
        }
        Err(WriteFailure::Other(reason)) => {
            let _ = fs::remove_file(&tmp_path);
            drop(guard);
            tracing::warn!(
                position,
                reason,
                "failed to persist prefix checkpoint to SSD"
            );
        }
    }
}

/// Persistent SSD prefix store for one `(model, layout)` partition.
pub struct DiskPrefixStore {
    config: DiskPrefixConfig,
    min_delta_tokens: usize,
    prompt_boundary_min_delta: usize,
    index: Arc<Mutex<DiskIndex>>,
    writer: Option<AsyncWriter>,
}

impl DiskPrefixStore {
    /// Open (or create) the partition directory and index all compatible
    /// `.magckpt` headers found on disk (plus header summaries of sibling
    /// partitions under `config.base_dir` for global budget & TTL enforcement).
    pub fn open(config: DiskPrefixConfig) -> Result<Self, String> {
        fs::create_dir_all(&config.base_dir).map_err(|error| {
            format!(
                "creating persistent prefix cache base directory {}: {error}",
                config.base_dir.display()
            )
        })?;
        fs::create_dir_all(&config.root).map_err(|error| {
            format!(
                "creating persistent prefix cache directory {}: {error}",
                config.root.display()
            )
        })?;
        exclude_from_backups(&config.base_dir);
        exclude_from_backups(&config.root);
        let mut store = Self {
            config,
            min_delta_tokens: 0,
            prompt_boundary_min_delta: 0,
            index: Arc::new(Mutex::new(DiskIndex::new())),
            writer: None,
        };
        store.scan_existing()?;
        let root = store.config.root.clone();
        let policy = store.eviction_policy();
        store
            .index
            .lock()
            .expect("disk prefix index lock poisoned")
            .enforce_budget(&root, policy, now_unix_secs());
        Ok(store)
    }

    fn eviction_policy(&self) -> EvictionPolicy {
        EvictionPolicy {
            max_bytes: self.config.max_bytes,
            ttl_seconds: self.config.ttl_seconds,
            free_space_floor_bytes: self.config.free_space_floor_bytes,
            free_space_floor_percent: self.config.free_space_floor_percent,
        }
    }

    #[cfg(test)]
    fn with_volume_probe(self, probe: VolumeSpaceProbe) -> Self {
        self.index
            .lock()
            .expect("disk prefix index lock poisoned")
            .volume_probe = probe;
        self
    }

    /// Enable the production write-discipline defaults (overridable via
    /// `MAGNITUDE_PREFIX_CACHE_MIN_DELTA` and
    /// `MAGNITUDE_PREFIX_CACHE_BOUNDARY_DELTA`).
    pub fn with_env_write_policy(self) -> Self {
        let parse_env = |name: &str, default: usize| -> usize {
            std::env::var(name)
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(default)
        };
        self.with_write_policy(
            parse_env("MAGNITUDE_PREFIX_CACHE_MIN_DELTA", DEFAULT_MIN_DELTA_TOKENS),
            parse_env(
                "MAGNITUDE_PREFIX_CACHE_BOUNDARY_DELTA",
                DEFAULT_BOUNDARY_MIN_DELTA_TOKENS,
            ),
        )
    }

    /// Configure minimum lineage token deltas before persisting another
    /// checkpoint on the same prefix chain.
    pub fn with_write_policy(
        mut self,
        min_delta_tokens: usize,
        prompt_boundary_min_delta: usize,
    ) -> Self {
        self.min_delta_tokens = min_delta_tokens;
        self.prompt_boundary_min_delta = prompt_boundary_min_delta;
        self
    }

    fn required_delta(&self, point: CachePoint) -> usize {
        match point {
            CachePoint::PromptBoundary => {
                self.prompt_boundary_min_delta.max(self.min_delta_tokens)
            }
            CachePoint::Branch | CachePoint::UserBranch | CachePoint::Terminal => {
                self.min_delta_tokens
            }
        }
    }

    pub fn config(&self) -> &DiskPrefixConfig {
        &self.config
    }

    /// Configured session idle debounce window before flushing coalesced dirty
    /// RAM prefix entries, or `None` when disabled.
    pub fn idle_flush_duration(&self) -> Option<Duration> {
        (self.config.idle_flush_seconds > 0)
            .then(|| Duration::from_secs(self.config.idle_flush_seconds))
    }

    pub fn is_write_paused(&self) -> bool {
        self.index
            .lock()
            .expect("disk prefix index lock poisoned")
            .is_write_paused()
    }

    /// Compute-cost admission gate: returns `true` when persisting a prefix of
    /// `position` tokens is worth the SSD write cost.
    ///
    /// When modeled cold prefill time (`estimated_prefill_secs`) is known and
    /// `min_prefill_seconds > 0`, enforces both the absolute time floor and the
    /// `saved_prefill_seconds / write_gib` payoff ratio. When pricing is not
    /// yet available, falls back to `position >= config.min_tokens`.
    pub fn admits_candidate(
        &self,
        position: usize,
        estimated_prefill_secs: Option<f64>,
        estimated_write_bytes: Option<u64>,
    ) -> bool {
        if self.config.max_bytes == 0 || position < MIN_PREFIX_HIT {
            return false;
        }
        if self.is_write_paused() {
            return false;
        }
        match estimated_prefill_secs {
            Some(secs) if self.config.min_prefill_seconds > 0.0 => {
                if !secs.is_finite() || secs < self.config.min_prefill_seconds {
                    return false;
                }
                if self.config.min_seconds_per_gib > 0.0 {
                    if let Some(bytes) = estimated_write_bytes.filter(|&b| b > 0) {
                        let gib = bytes as f64 / (1u64 << 30) as f64;
                        if secs / gib < self.config.min_seconds_per_gib {
                            return false;
                        }
                    }
                }
                true
            }
            _ => position >= self.config.min_tokens,
        }
    }

    pub fn len(&self) -> usize {
        self.index
            .lock()
            .expect("disk prefix index lock poisoned")
            .entries
            .len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Bytes stored on disk by the active `(model, layout)` partition.
    pub fn total_bytes(&self) -> u64 {
        self.index
            .lock()
            .expect("disk prefix index lock poisoned")
            .total_bytes
    }

    /// Bytes stored on disk across ALL partitions under `config.base_dir`.
    pub fn global_total_bytes(&self) -> u64 {
        self.index
            .lock()
            .expect("disk prefix index lock poisoned")
            .global_total_bytes()
    }

    /// Block until all queued asynchronous writes finish (used by tests and
    /// clean teardown).
    pub fn flush_async(&mut self) {
        self.writer.take();
    }

    /// Remove every cached checkpoint and chunk across all partitions under
    /// `config.base_dir`. Returns total bytes freed.
    pub fn clear_all(&mut self) -> Result<u64, String> {
        self.flush_async();
        let mut index = self.index.lock().expect("disk prefix index lock poisoned");
        let before = index.global_total_bytes();
        while !index.entries.is_empty() {
            index.evict_active_idx(&self.config.root, 0);
        }
        let foreign_dirs: Vec<PathBuf> = index.foreign.keys().cloned().collect();
        for dir in foreign_dirs {
            if let Some(mut part) = index.foreign.remove(&dir) {
                while !part.entries.is_empty() {
                    part.remove_entry(&dir, 0);
                }
            }
        }
        Ok(before.saturating_sub(index.global_total_bytes()))
    }

    fn scan_existing(&mut self) -> Result<(), String> {
        let started = Instant::now();
        let read_dir = fs::read_dir(&self.config.root).map_err(|error| {
            format!(
                "reading persistent prefix cache directory {}: {error}",
                self.config.root.display()
            )
        })?;
        let mut loaded = Vec::new();
        for item in read_dir {
            let Ok(entry) = item else { continue };
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if name.contains(".tmp.") {
                let _ = fs::remove_file(&path);
                continue;
            }
            if path.extension().and_then(|e| e.to_str()) != Some(FILE_EXTENSION) {
                continue;
            }
            match self.read_header_entry(&path) {
                Ok(Some(indexed)) => loaded.push(indexed),
                Ok(None) => {}
                Err(reason) => {
                    tracing::warn!(
                        path = %path.display(),
                        reason,
                        "ignoring unreadable persistent prefix checkpoint"
                    );
                }
            }
        }
        loaded.sort_by_key(|entry| entry.last_used_unix);
        let mut index = self.index.lock().expect("disk prefix index lock poisoned");
        for mut entry in loaded {
            index.clock = index.clock.saturating_add(1);
            entry.last_use = index.clock;
            entry.id = index.next_id;
            index.next_id = index.next_id.saturating_add(1);
            index.total_bytes = index.total_bytes.saturating_add(entry.file_bytes);
            index.add_chunk_refs(&entry.chunks);
            index.entries.push(entry);
        }
        // Sweep orphaned `.magblk` or `.tmp.*` files left behind in `chunks/`
        // after an unclean shutdown or previous eviction.
        let chunks_dir = self.config.root.join(CHUNK_DIR);
        if let Ok(chunk_items) = fs::read_dir(&chunks_dir) {
            for item in chunk_items {
                let Ok(entry) = item else { continue };
                let path = entry.path();
                let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                if name.contains(".tmp.") {
                    let _ = fs::remove_file(&path);
                    continue;
                }
                if path.extension().and_then(|e| e.to_str()) != Some(CHUNK_EXTENSION) {
                    continue;
                }
                let keep = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .and_then(parse_hex_32)
                    .is_some_and(|hash| index.chunks.contains_key(&hash));
                if !keep {
                    let _ = fs::remove_file(&path);
                }
            }
        }
        // Scan sibling `(model, layout)` partitions under `base_dir` for global
        // disk budget, TTL, and low-space enforcement across all models.
        if self.config.base_dir != self.config.root {
            if let Ok(siblings) = fs::read_dir(&self.config.base_dir) {
                for item in siblings {
                    let Ok(entry) = item else { continue };
                    let dir = entry.path();
                    if dir == self.config.root || !dir.is_dir() {
                        continue;
                    }
                    let part = scan_foreign_partition(&dir);
                    if !part.entries.is_empty() {
                        index.foreign.insert(dir, part);
                    }
                }
            }
        }
        if !index.entries.is_empty() || !index.foreign.is_empty() {
            tracing::info!(
                entries = index.entries.len(),
                chunks = index.chunks.len(),
                foreign_partitions = index.foreign.len(),
                total_mib = format_args!("{:.1}", index.global_total_bytes() as f64 / (1024.0 * 1024.0)),
                scan_ms = format_args!("{:.2}", started.elapsed().as_secs_f64() * 1000.0),
                root = %self.config.root.display(),
                "indexed persistent SSD prefix checkpoints"
            );
        }
        Ok(())
    }

    fn read_header_entry(&self, path: &Path) -> Result<Option<DiskIndexEntry>, String> {
        let metadata = fs::metadata(path).map_err(|e| e.to_string())?;
        let file_bytes = metadata.len();
        if file_bytes < PREAMBLE_BYTES {
            return Err("file shorter than preamble".into());
        }
        let mut file = File::open(path).map_err(|e| e.to_string())?;
        let mut preamble = [0u8; PREAMBLE_BYTES as usize];
        file.read_exact(&mut preamble).map_err(|e| e.to_string())?;
        let version = if &preamble[0..8] == FILE_MAGIC_V2 {
            FormatVersion::V2
        } else if &preamble[0..8] == FILE_MAGIC_V1 {
            FormatVersion::V1
        } else {
            return Err("invalid magic".into());
        };
        let header_len = u64::from_le_bytes(preamble[8..16].try_into().expect("8 bytes"));
        let payload_len = u64::from_le_bytes(preamble[16..24].try_into().expect("8 bytes"));
        let header_crc32 = u32::from_le_bytes(preamble[24..28].try_into().expect("4 bytes"));
        let payload_crc32 = u32::from_le_bytes(preamble[28..32].try_into().expect("4 bytes"));
        if header_len > MAX_HEADER_BYTES {
            return Err(format!("header length {header_len} exceeds limit"));
        }
        let expected_size = PREAMBLE_BYTES
            .checked_add(header_len)
            .and_then(|v| v.checked_add(payload_len))
            .ok_or("checkpoint file length overflows")?;
        if file_bytes != expected_size {
            return Err(format!(
                "file size {file_bytes} differs from preamble size {expected_size}"
            ));
        }
        let header_len_usize =
            usize::try_from(header_len).map_err(|_| "header length exceeds usize")?;
        let mut header_bytes = vec![0u8; header_len_usize];
        file.read_exact(&mut header_bytes)
            .map_err(|e| e.to_string())?;
        if crc32(&header_bytes) != header_crc32 {
            return Err("header CRC-32 mismatch".into());
        }
        let (
            model_identity,
            layout_fingerprint,
            point,
            key,
            method,
            logical_payload_bytes,
            saved_prefill_ms,
            chunks,
        ) = match version {
            FormatVersion::V1 => {
                let h: DiskEntryHeaderV1 = postcard::from_bytes(&header_bytes)
                    .map_err(|e| format!("header v1 decode: {e}"))?;
                (
                    h.model_identity,
                    h.layout_fingerprint,
                    h.point,
                    h.key,
                    h.method,
                    file_bytes,
                    0,
                    Vec::new(),
                )
            }
            FormatVersion::V2 => {
                let h: DiskEntryHeaderV2 = postcard::from_bytes(&header_bytes)
                    .map_err(|e| format!("header v2 decode: {e}"))?;
                // Ensure all referenced content-addressed chunks are present on disk.
                for chunk in &h.chunks {
                    let cpath = chunk_path(&self.config.root, &chunk.hash);
                    let meta = fs::metadata(&cpath).map_err(|e| {
                        format!("missing chunk {}: {e}", hex_prefix(&chunk.hash, 8))
                    })?;
                    if meta.len() != chunk.byte_len {
                        return Err(format!(
                            "chunk {} size {} differs from header {}",
                            hex_prefix(&chunk.hash, 8),
                            meta.len(),
                            chunk.byte_len
                        ));
                    }
                }
                (
                    h.model_identity,
                    h.layout_fingerprint,
                    h.point,
                    h.key,
                    h.method,
                    h.logical_payload_bytes.max(file_bytes),
                    h.saved_prefill_ms,
                    h.chunks,
                )
            }
        };
        if model_identity != self.config.model_identity
            || layout_fingerprint != self.config.layout_fingerprint
        {
            return Ok(None);
        }
        let position = key.position();
        if position == 0 || !exported_method_accounts_for(&method, position) {
            return Err("header method checkpoint does not account for key position".into());
        }
        let compatibility = exported_method_compatibility(&method);
        let mtime_secs = metadata
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_secs());
        Ok(Some(DiskIndexEntry {
            id: 0,
            version,
            path: path.to_path_buf(),
            file_bytes,
            logical_payload_bytes,
            payload_offset: PREAMBLE_BYTES + header_len,
            payload_len,
            payload_crc32,
            chunks,
            point,
            key,
            method,
            compatibility,
            saved_prefill_ms,
            hits: 0,
            last_used_unix: mtime_secs,
            last_use: mtime_secs,
        }))
    }

    /// Deepest exact-boundary position available on disk for `path` below
    /// `bound`, without touching the filesystem.
    pub fn deepest(&self, path: PrefixPath, bound: usize) -> usize {
        self.find_deeper(path, bound, 0)
            .map_or(0, DiskHit::position)
    }

    /// Deepest shared boundary with any indexed disk prefix key.
    pub fn shared_boundary(&self, path: PrefixPath) -> usize {
        self.index
            .lock()
            .expect("disk prefix index lock poisoned")
            .entries
            .iter()
            .map(|entry| path.shared_boundary(&entry.key))
            .max()
            .unwrap_or(0)
    }

    /// Find the deepest exact-boundary on-disk checkpoint strictly deeper than
    /// `min_position` that can resume `path` below `bound`.
    pub fn find_deeper(
        &self,
        path: PrefixPath,
        bound: usize,
        min_position: usize,
    ) -> Option<DiskHit> {
        let limit = bound.checked_sub(1)?;
        let floor = min_position.max(MIN_PREFIX_HIT.saturating_sub(1));
        let index = self.index.lock().expect("disk prefix index lock poisoned");
        let mut best: Option<(u64, usize, u64)> = None;
        for entry in &index.entries {
            let entry_pos = entry.position();
            if entry_pos <= floor || entry_pos > limit {
                continue;
            }
            if let Some((_, best_pos, best_use)) = best {
                if entry_pos < best_pos || (entry_pos == best_pos && entry.last_use <= best_use) {
                    continue;
                }
            }
            if !entry
                .compatibility
                .resumes(path.method(), path.token_at(entry_pos))
            {
                continue;
            }
            if path.shared_boundary(&entry.key) < entry_pos {
                continue;
            }
            best = Some((entry.id, entry_pos, entry.last_use));
        }
        best.map(|(id, position, _)| DiskHit { id, position })
    }

    /// Stream and integrity-verify the checkpoint payload for `hit` from SSD.
    ///
    /// If the backing file vanished or fails CRC-32 / decode validation, the
    /// entry is removed from the index (and any corrupt file unlinked) before
    /// returning `Err`.
    pub fn load(&mut self, hit: DiskHit) -> Result<LoadedDiskPrefix, String> {
        let started = Instant::now();
        let (version, path, payload_offset, payload_len, logical_bytes, expected_crc, position, point, method) = {
            let index = self.index.lock().expect("disk prefix index lock poisoned");
            let Some(entry) = index.entries.iter().find(|e| e.id == hit.id) else {
                return Err("persistent prefix cache entry no longer indexed".into());
            };
            (
                entry.version,
                entry.path.clone(),
                entry.payload_offset,
                entry.payload_len,
                entry.logical_payload_bytes,
                entry.payload_crc32,
                entry.position(),
                entry.point,
                entry.method.clone(),
            )
        };

        let root = self.config.root.clone();
        let result = (|| -> Result<ExportedResumeState, String> {
            let mut file = File::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
            disable_page_cache(&file);
            file.seek(SeekFrom::Start(payload_offset))
                .map_err(|e| format!("seek {}: {e}", path.display()))?;
            let buffered = BufReader::with_capacity(IO_BUF_BYTES, file);
            let mut reader = Crc32Reader::new(buffered);
            let state = match version {
                FormatVersion::V1 => ExportedResumeState::read_from(&mut reader, payload_len)
                    .map_err(|e| format!("decode {}: {e}", path.display()))?,
                FormatVersion::V2 => read_v2_resume_state(&mut reader, &root, payload_len)
                    .map_err(|e| format!("decode v2 {}: {e}", path.display()))?,
            };
            if reader.bytes_read != payload_len {
                return Err(format!(
                    "decoded {} payload bytes, expected {payload_len}",
                    reader.bytes_read
                ));
            }
            let actual_crc = reader.finish();
            if actual_crc != expected_crc {
                return Err(format!(
                    "payload CRC-32 mismatch (got {actual_crc:#010x}, expected {expected_crc:#010x})"
                ));
            }
            if state.target.position != position {
                return Err(format!(
                    "payload position {} differs from header position {position}",
                    state.target.position
                ));
            }
            Ok(state)
        })();

        match result {
            Ok(state) => {
                touch_mtime(&path);
                let now_unix = now_unix_secs();
                {
                    let mut index = self.index.lock().expect("disk prefix index lock poisoned");
                    index.clock = index.clock.saturating_add(1);
                    let clock = index.clock;
                    if let Some(entry) = index.entries.iter_mut().find(|e| e.id == hit.id) {
                        entry.last_use = clock;
                        entry.last_used_unix = now_unix;
                        entry.hits = entry.hits.saturating_add(1);
                    }
                }
                let load_ms = started.elapsed().as_secs_f64() * 1000.0;
                let total_bytes = logical_bytes.max(payload_len);
                let mib = total_bytes as f64 / (1024.0 * 1024.0);
                let bw_mibs = if load_ms > 0.0 {
                    mib / (load_ms / 1000.0)
                } else {
                    0.0
                };
                tracing::info!(
                    position,
                    payload_mib = format_args!("{mib:.1}"),
                    load_ms = format_args!("{load_ms:.2}"),
                    throughput_mibs = format_args!("{bw_mibs:.0}"),
                    "loaded persistent prefix checkpoint from SSD"
                );
                Ok(LoadedDiskPrefix {
                    position,
                    point,
                    state,
                    method,
                    payload_bytes: total_bytes,
                    load_ms,
                })
            }
            Err(reason) => {
                let removed_path = {
                    let mut index = self.index.lock().expect("disk prefix index lock poisoned");
                    index.remove_by_id(hit.id, &self.config.root)
                };
                if let Some(path) = removed_path {
                    let _ = fs::remove_file(&path);
                }
                Err(reason)
            }
        }
    }

    fn ensure_writer(&mut self) -> Result<&SyncSender<WriteJob>, String> {
        if self.writer.is_none() {
            let (tx, rx) = mpsc::sync_channel::<WriteJob>(ASYNC_WRITE_QUEUE_CAP);
            let index = Arc::clone(&self.index);
            let handle = seismic_threads::spawn("magnitude-ckpt-writer", move || {
                while let Ok(job) = rx.recv() {
                    finish_write_job(job, &index);
                }
            })
            .map_err(|e| format!("spawning checkpoint writer thread: {e}"))?;
            self.writer = Some(AsyncWriter {
                tx: Some(tx),
                handle: Some(handle),
            });
        }
        self.writer
            .as_ref()
            .and_then(|w| w.tx.as_ref())
            .ok_or_else(|| "checkpoint writer channel closed".into())
    }

    /// Persist `(key, point, state, method)` asynchronously on a single
    /// background thread using `F_NOCACHE` (macOS), compute-cost admission,
    /// free-space floor enforcement, and lineage min-delta gating so the
    /// scheduler owner thread never stalls on SSD writes.
    pub fn save_async(
        &mut self,
        key: PrefixKey,
        point: CachePoint,
        state: &ResumeState,
        method: &MethodCheckpoint,
    ) -> Result<bool, String> {
        self.save_async_with_meta(key, point, state, method, None, 0)
    }

    /// Like [`Self::save_async`], carrying optional modeled cold prefill time
    /// and observed RAM hits for compute-cost admission and value-aware
    /// eviction.
    pub fn save_async_with_meta(
        &mut self,
        key: PrefixKey,
        point: CachePoint,
        state: &ResumeState,
        method: &MethodCheckpoint,
        estimated_prefill_secs: Option<f64>,
        hits: u64,
    ) -> Result<bool, String> {
        let position = key.position();
        if !self.admits_candidate(position, estimated_prefill_secs, None) {
            return Ok(false);
        }
        let compatibility = method.compatibility();
        let min_delta = self.required_delta(point);
        {
            let mut index = self.index.lock().expect("disk prefix index lock poisoned");
            if index.covered_within_delta(&key, compatibility, min_delta) {
                return Ok(false);
            }
        }
        let started = Instant::now();
        let Some(exported_state) = state.export_for_disk()? else {
            return Ok(false);
        };
        let payload_bytes = exported_state.payload_bytes();
        if !self.admits_candidate(position, estimated_prefill_secs, Some(payload_bytes)) {
            return Ok(false);
        }
        let exported_method = method.export_for_disk(state.boundary())?;
        let policy = self.eviction_policy();
        let seq = {
            let mut index = self.index.lock().expect("disk prefix index lock poisoned");
            if index.covered_within_delta(&key, compatibility, min_delta) {
                return Ok(false);
            }
            if !index.ensure_free_space(
                &self.config.base_dir,
                &self.config.root,
                policy,
                payload_bytes.saturating_add(4096),
                now_unix_secs(),
            ) {
                return Ok(false);
            }
            index.write_seq = index.write_seq.saturating_add(1);
            let seq = index.write_seq;
            index.in_flight.push((seq, key.clone(), compatibility));
            seq
        };
        let saved_prefill_ms = estimated_prefill_secs
            .filter(|s| s.is_finite() && *s > 0.0)
            .map_or(0, |s| (s * 1000.0).round() as u64);
        let job = WriteJob {
            seq,
            base_dir: self.config.base_dir.clone(),
            root: self.config.root.clone(),
            model_identity: self.config.model_identity,
            layout_fingerprint: self.config.layout_fingerprint,
            point,
            key,
            method: exported_method,
            compatibility,
            exported_state,
            saved_prefill_ms,
            hits,
            policy,
            started,
        };
        let tx = match self.ensure_writer() {
            Ok(tx) => tx,
            Err(err) => {
                self.index
                    .lock()
                    .expect("disk prefix index lock poisoned")
                    .in_flight
                    .retain(|(s, _, _)| *s != seq);
                return Err(err);
            }
        };
        if point == CachePoint::Terminal {
            if tx.send(job).is_err() {
                self.index
                    .lock()
                    .expect("disk prefix index lock poisoned")
                    .in_flight
                    .retain(|(s, _, _)| *s != seq);
                return Err("checkpoint writer thread terminated".into());
            }
            Ok(true)
        } else {
            match tx.try_send(job) {
                Ok(()) => Ok(true),
                Err(TrySendError::Full(_)) => {
                    self.index
                        .lock()
                        .expect("disk prefix index lock poisoned")
                        .in_flight
                        .retain(|(s, _, _)| *s != seq);
                    Ok(false)
                }
                Err(TrySendError::Disconnected(_)) => {
                    self.index
                        .lock()
                        .expect("disk prefix index lock poisoned")
                        .in_flight
                        .retain(|(s, _, _)| *s != seq);
                    Err("checkpoint writer thread terminated".into())
                }
            }
        }
    }

    /// Persist `(key, point, state, method)` atomically to SSD synchronously
    /// if eligible and not already subsumed on disk. Returns `Ok(true)` if a
    /// new file was written, `Ok(false)` if skipped/deduplicated.
    pub fn save(
        &mut self,
        key: PrefixKey,
        point: CachePoint,
        state: &ResumeState,
        method: &MethodCheckpoint,
    ) -> Result<bool, String> {
        let position = key.position();
        if !self.admits_candidate(position, None, None) {
            return Ok(false);
        }
        let compatibility = method.compatibility();
        let min_delta = self.required_delta(point);
        {
            let mut index = self.index.lock().expect("disk prefix index lock poisoned");
            if index.covered_within_delta(&key, compatibility, min_delta) {
                return Ok(false);
            }
        }
        let started = Instant::now();
        let Some(exported_state) = state.export_for_disk()? else {
            return Ok(false);
        };
        let exported_method = method.export_for_disk(state.boundary())?;
        self.save_exported(key, point, &exported_state, exported_method, started)
    }

    /// Persist an already-exported `(state, method)` pair atomically to SSD.
    pub fn save_exported(
        &mut self,
        key: PrefixKey,
        point: CachePoint,
        exported_state: &ExportedResumeState,
        exported_method: ExportedMethodCheckpoint,
        started: Instant,
    ) -> Result<bool, String> {
        self.save_exported_with_meta(key, point, exported_state, exported_method, None, 0, started)
    }

    /// Like [`Self::save_exported`], carrying optional modeled prefill cost
    /// and hit count for compute-cost gating and value-aware eviction.
    #[allow(clippy::too_many_arguments)]
    pub fn save_exported_with_meta(
        &mut self,
        key: PrefixKey,
        point: CachePoint,
        exported_state: &ExportedResumeState,
        exported_method: ExportedMethodCheckpoint,
        estimated_prefill_secs: Option<f64>,
        hits: u64,
        started: Instant,
    ) -> Result<bool, String> {
        let position = key.position();
        let payload_bytes = exported_state.payload_bytes();
        if !self.admits_candidate(position, estimated_prefill_secs, Some(payload_bytes)) {
            return Ok(false);
        }
        let compatibility = exported_method_compatibility(&exported_method);
        let min_delta = self.required_delta(point);
        let policy = self.eviction_policy();
        let write_seq = {
            let mut index = self.index.lock().expect("disk prefix index lock poisoned");
            if index.covered_within_delta(&key, compatibility, min_delta) {
                return Ok(false);
            }
            if !index.ensure_free_space(
                &self.config.base_dir,
                &self.config.root,
                policy,
                payload_bytes.saturating_add(4096),
                now_unix_secs(),
            ) {
                return Ok(false);
            }
            index.write_seq = index.write_seq.saturating_add(1);
            index.write_seq
        };

        let stem_header = DiskEntryHeaderV1 {
            model_identity: self.config.model_identity,
            layout_fingerprint: self.config.layout_fingerprint,
            point,
            key: key.clone(),
            method: exported_method.clone(),
        };
        let stem_bytes =
            postcard::to_allocvec(&stem_header).map_err(|e| format!("header encode: {e}"))?;
        let file_stem = entry_file_stem(
            &self.config.model_identity,
            &self.config.layout_fingerprint,
            &stem_bytes,
        );
        let final_path = self.config.root.join(format!("{file_stem}.{FILE_EXTENSION}"));
        let tmp_path = self.config.root.join(format!(
            "{file_stem}.tmp.{}.{}",
            std::process::id(),
            write_seq
        ));
        let saved_prefill_ms = estimated_prefill_secs
            .filter(|s| s.is_finite() && *s > 0.0)
            .map_or(0, |s| (s * 1000.0).round() as u64);

        let stats = match write_v2_checkpoint_file(
            &self.config.root,
            write_seq,
            &tmp_path,
            self.config.model_identity,
            self.config.layout_fingerprint,
            point,
            &key,
            &exported_method,
            exported_state,
            saved_prefill_ms,
        ) {
            Ok(Some(stats)) => stats,
            Ok(None) => {
                let _ = fs::remove_file(&tmp_path);
                return Ok(false);
            }
            Err(WriteFailure::StorageFull(msg)) => {
                let _ = fs::remove_file(&tmp_path);
                self.index
                    .lock()
                    .expect("disk prefix index lock poisoned")
                    .trip_enospc_breaker(&self.config.root, now_unix_secs());
                return Err(msg);
            }
            Err(err) => {
                let _ = fs::remove_file(&tmp_path);
                return Err(err.into_message());
            }
        };
        let entry_chunk_bytes: u64 = stats.unique_chunks.iter().map(|c| c.byte_len).sum();
        if stats.manifest_bytes.saturating_add(entry_chunk_bytes) > self.config.max_bytes {
            let _ = fs::remove_file(&tmp_path);
            return Ok(false);
        }
        if let Err(error) = fs::rename(&tmp_path, &final_path) {
            let _ = fs::remove_file(&tmp_path);
            if is_storage_full_error(&error) {
                self.index
                    .lock()
                    .expect("disk prefix index lock poisoned")
                    .trip_enospc_breaker(&self.config.root, now_unix_secs());
            }
            return Err(format!("renaming to {}: {error}", final_path.display()));
        }

        let written_mib =
            (stats.manifest_bytes + stats.new_chunk_bytes_written) as f64 / (1024.0 * 1024.0);
        let reused_mib = stats.reused_chunk_bytes as f64 / (1024.0 * 1024.0);
        let total_chunks = stats.unique_chunks.len();
        let now_unix = now_unix_secs();
        let (entries, store_mib) = {
            let mut index = self.index.lock().expect("disk prefix index lock poisoned");
            index.record_written(
                DiskIndexEntry {
                    id: 0,
                    version: FormatVersion::V2,
                    path: final_path,
                    file_bytes: stats.manifest_bytes,
                    logical_payload_bytes: stats.logical_payload_bytes,
                    payload_offset: stats.payload_offset,
                    payload_len: stats.payload_len,
                    payload_crc32: stats.payload_crc32,
                    chunks: stats.unique_chunks,
                    point,
                    key,
                    method: exported_method,
                    compatibility,
                    saved_prefill_ms,
                    hits,
                    last_used_unix: now_unix,
                    last_use: 0,
                },
                &self.config.root,
                policy,
            );
            (
                index.entries.len(),
                index.global_total_bytes() as f64 / (1024.0 * 1024.0),
            )
        };

        let save_ms = started.elapsed().as_secs_f64() * 1000.0;
        tracing::info!(
            position,
            written_mib = format_args!("{written_mib:.1}"),
            reused_mib = format_args!("{reused_mib:.1}"),
            chunks = total_chunks,
            store_mib = format_args!("{store_mib:.1}"),
            save_ms = format_args!("{save_ms:.2}"),
            entries,
            "saved persistent prefix checkpoint to SSD"
        );
        Ok(true)
    }

    /// Whether an indexed on-disk checkpoint already durably covers `key` at
    /// its exact boundary (zero uncovered tail tokens).
    pub fn has_exact_persisted(&self, key: &PrefixKey) -> bool {
        self.index
            .lock()
            .expect("disk prefix index lock poisoned")
            .entries
            .iter()
            .any(|entry| entry.key == *key)
    }

    /// Deepest on-disk checkpoint covering `key` (exact match or ancestor
    /// prefix): returns `(disk_logical_bytes, uncovered_tail_tokens)` so the
    /// memory ledger can price RAM prefix eviction at SSD reload cost plus
    /// only the uncovered tail rather than full cold prefill.
    pub fn persisted_coverage_for(&self, key: &PrefixKey) -> Option<(u64, u64)> {
        let target_pos = key.position();
        self.index
            .lock()
            .expect("disk prefix index lock poisoned")
            .entries
            .iter()
            .filter(|entry| entry.key.position() <= target_pos && entry.key.is_prefix_of(key))
            .max_by_key(|entry| entry.key.position())
            .map(|entry| {
                (
                    entry.logical_payload_bytes,
                    target_pos.saturating_sub(entry.key.position()) as u64,
                )
            })
    }
}

/// Header-only scan of a sibling `(model, layout)` partition under `base_dir`
/// so global budget, TTL, and low-disk-space eviction account for every cached
/// model without reading payloads.
fn scan_foreign_partition(dir: &Path) -> ForeignPartition {
    let mut part = ForeignPartition::default();
    let Ok(read_dir) = fs::read_dir(dir) else {
        return part;
    };
    for item in read_dir {
        let Ok(entry) = item else { continue };
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.contains(".tmp.") {
            let _ = fs::remove_file(&path);
            continue;
        }
        if path.extension().and_then(|e| e.to_str()) != Some(FILE_EXTENSION) {
            continue;
        }
        if let Some(foreign) = read_foreign_header(&path) {
            part.add_entry(foreign);
        }
    }
    part
}

fn read_foreign_header(path: &Path) -> Option<ForeignEntry> {
    let metadata = fs::metadata(path).ok()?;
    let file_bytes = metadata.len();
    if file_bytes < PREAMBLE_BYTES {
        return None;
    }
    let mut file = File::open(path).ok()?;
    let mut preamble = [0u8; PREAMBLE_BYTES as usize];
    file.read_exact(&mut preamble).ok()?;
    let version = if &preamble[0..8] == FILE_MAGIC_V2 {
        FormatVersion::V2
    } else if &preamble[0..8] == FILE_MAGIC_V1 {
        FormatVersion::V1
    } else {
        return None;
    };
    let header_len = u64::from_le_bytes(preamble[8..16].try_into().ok()?);
    let header_crc32 = u32::from_le_bytes(preamble[24..28].try_into().ok()?);
    if header_len > MAX_HEADER_BYTES {
        return None;
    }
    let mut header_bytes = vec![0u8; usize::try_from(header_len).ok()?];
    file.read_exact(&mut header_bytes).ok()?;
    if crc32(&header_bytes) != header_crc32 {
        return None;
    }
    let mtime_secs = metadata
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    match version {
        FormatVersion::V1 => {
            let h: DiskEntryHeaderV1 = postcard::from_bytes(&header_bytes).ok()?;
            Some(ForeignEntry {
                path: path.to_path_buf(),
                file_bytes,
                chunks: Vec::new(),
                position: h.key.position(),
                saved_prefill_ms: 0,
                hits: 0,
                last_used_unix: mtime_secs,
            })
        }
        FormatVersion::V2 => {
            let h: DiskEntryHeaderV2 = postcard::from_bytes(&header_bytes).ok()?;
            Some(ForeignEntry {
                path: path.to_path_buf(),
                file_bytes,
                chunks: h.chunks,
                position: h.key.position(),
                saved_prefill_ms: h.saved_prefill_ms,
                hits: 0,
                last_used_unix: mtime_secs,
            })
        }
    }
}

fn exported_method_compatibility(method: &ExportedMethodCheckpoint) -> CheckpointCompatibility {
    match method {
        ExportedMethodCheckpoint::Plain => CheckpointCompatibility::Plain,
        ExportedMethodCheckpoint::Mtp(draft) => CheckpointCompatibility::Mtp {
            entered: match draft.tail {
                ExportedDraftTail::Entered(token) => Some(token),
                ExportedDraftTail::Trailing { .. } => None,
            },
        },
        ExportedMethodCheckpoint::DFlash(draft) => CheckpointCompatibility::DFlash {
            entered: match draft.tail {
                ExportedDraftTail::Entered(token) => Some(token),
                ExportedDraftTail::Trailing { .. } => None,
            },
        },
    }
}

fn exported_method_accounts_for(method: &ExportedMethodCheckpoint, rows: usize) -> bool {
    let draft_rows = |draft: &magnitude_generation::ExportedDraftCheckpoint| -> usize {
        let tail_rows = match &draft.tail {
            ExportedDraftTail::Entered(_) => 0,
            ExportedDraftTail::Trailing { pending, open } => {
                pending.as_ref().map_or(0, |p| p.tokens.len()) + usize::from(open.is_some())
            }
        };
        draft.position + tail_rows + draft.skipped
    };
    match method {
        ExportedMethodCheckpoint::Plain => true,
        ExportedMethodCheckpoint::Mtp(draft) | ExportedMethodCheckpoint::DFlash(draft) => {
            draft_rows(draft) == rows
        }
    }
}

fn entry_file_stem(
    model_identity: &[u8; 32],
    layout_fingerprint: &[u8; 32],
    header_bytes: &[u8],
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"magnitude-disk-prefix-key-v1");
    hasher.update(model_identity);
    hasher.update(layout_fingerprint);
    hasher.update(header_bytes);
    let digest: [u8; 32] = hasher.finalize().into();
    hex_prefix(&digest, 16)
}

fn hex_prefix(bytes: &[u8], count: usize) -> String {
    let mut out = String::with_capacity(count * 2);
    for &byte in bytes.iter().take(count) {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

fn parse_hex_32(hex: &str) -> Option<[u8; 32]> {
    if hex.len() != 64 || !hex.is_ascii() {
        return None;
    }
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(out)
}

/// Slice-by-4 IEEE 802.3 CRC-32 tables stored in `.rodata` (4 KiB total).
const CRC32_TABLES: [[u32; 256]; 4] = {
    let mut tables = [[0u32; 256]; 4];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            crc = if (crc & 1) != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
            bit += 1;
        }
        tables[0][i] = crc;
        i += 1;
    }
    let mut i = 0usize;
    while i < 256 {
        let mut crc = tables[0][i];
        let mut t = 1usize;
        while t < 4 {
            crc = (crc >> 8) ^ tables[0][(crc & 0xFF) as usize];
            tables[t][i] = crc;
            t += 1;
        }
        i += 1;
    }
    tables
};

#[derive(Clone, Copy)]
struct Crc32Hasher {
    state: u32,
}

impl Crc32Hasher {
    const fn new() -> Self {
        Self { state: 0xFFFF_FFFF }
    }

    fn update(&mut self, bytes: &[u8]) {
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("crc") {
            // SAFETY: CPU feature `crc` was checked dynamically above.
            self.state = unsafe { crc32_aarch64(self.state, bytes) };
            return;
        }
        self.state = crc32_software(self.state, bytes);
    }

    const fn finish(self) -> u32 {
        !self.state
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
unsafe fn crc32_aarch64(mut crc: u32, bytes: &[u8]) -> u32 {
    use std::arch::aarch64::{__crc32b, __crc32d};
    let mut chunks = bytes.chunks_exact(8);
    for chunk in &mut chunks {
        let word = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        crc = __crc32d(crc, word);
    }
    for &byte in chunks.remainder() {
        crc = __crc32b(crc, byte);
    }
    crc
}

fn crc32_software(mut crc: u32, bytes: &[u8]) -> u32 {
    let mut chunks = bytes.chunks_exact(4);
    for chunk in &mut chunks {
        let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        crc ^= word;
        crc = CRC32_TABLES[3][(crc & 0xFF) as usize]
            ^ CRC32_TABLES[2][((crc >> 8) & 0xFF) as usize]
            ^ CRC32_TABLES[1][((crc >> 16) & 0xFF) as usize]
            ^ CRC32_TABLES[0][((crc >> 24) & 0xFF) as usize];
    }
    for &byte in chunks.remainder() {
        crc = (crc >> 8) ^ CRC32_TABLES[0][((crc ^ u32::from(byte)) & 0xFF) as usize];
    }
    crc
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut h = Crc32Hasher::new();
    h.update(bytes);
    h.finish()
}

struct Crc32Writer<W> {
    inner: W,
    hasher: Crc32Hasher,
    bytes_written: u64,
}

impl<W: Write> Crc32Writer<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            hasher: Crc32Hasher::new(),
            bytes_written: 0,
        }
    }

    fn finish(self) -> u32 {
        self.hasher.finish()
    }
}

impl<W: Write> Write for Crc32Writer<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.hasher.update(&buf[..n]);
        self.bytes_written = self.bytes_written.saturating_add(n as u64);
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

struct Crc32Reader<R> {
    inner: R,
    hasher: Crc32Hasher,
    bytes_read: u64,
}

impl<R: Read> Crc32Reader<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            hasher: Crc32Hasher::new(),
            bytes_read: 0,
        }
    }

    fn finish(self) -> u32 {
        self.hasher.finish()
    }
}

impl<R: Read> Read for Crc32Reader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.hasher.update(&buf[..n]);
        self.bytes_read = self.bytes_read.saturating_add(n as u64);
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::SystemTime;
    use magnitude_family_contracts::{InputLayout, PromptCoordinates, TokenId};
    use magnitude_generation::{ExportedDraftCheckpoint, ExportedOpenFeature, MethodChoice};
    use magnitude_state::{ExportedCheckpoint, ExportedHistoryDomain};

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "magnitude-disk-prefix-test-{name}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn sample_export(tokens: &[TokenId], fp: [u8; 32], fill: u8) -> ExportedResumeState {
        ExportedResumeState {
            target: ExportedCheckpoint {
                layout_fingerprint: fp,
                position: tokens.len(),
                history_start: 0,
                tape: 0,
                domains: vec![ExportedHistoryDomain {
                    start: 0,
                    row_count: tokens.len(),
                    planes: vec![vec![fill; tokens.len() * 16]],
                }],
                bank: Some(vec![vec![fill ^ 0x5A; 4096]]),
            },
            head: None,
            boundary: Some(vec![fill.wrapping_add(1); 64]),
            tokens: tokens.to_vec(),
        }
    }

    #[test]
    fn crc32_matches_ieee_standard_check_vector() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0x0000_0000);
        // Verify hardware path matches software path across unaligned lengths.
        let data: Vec<u8> = (0..1031).map(|i| (i * 37 + 13) as u8).collect();
        assert_eq!(crc32(&data), !crc32_software(0xFFFF_FFFF, &data));
    }

    #[test]
    fn save_reopen_prefix_lookup_and_corruption_recovery() {
        let root = temp_dir("roundtrip");
        let model_id = [0x11u8; 32];
        let layout_fp = [0x22u8; 32];
        let cfg = DiskPrefixConfig::for_partition(
            root.clone(),
            model_id,
            layout_fp,
            64 << 20,
            MIN_PREFIX_HIT,
        );

        let prompt: Vec<TokenId> = (0..128).map(|i| TokenId(i + 1)).collect();
        let layout = InputLayout::new(prompt.len(), Vec::new()).unwrap();
        let coords = PromptCoordinates::linear(prompt.len()).unwrap();
        let path = PrefixPath::new(None, &prompt, &[], &layout, &coords, MethodChoice::Mtp { proposals: 8 });
        let key = path.key(127);

        let exported_state = sample_export(&prompt[..127], layout_fp, 0x33);
        let exported_method = ExportedMethodCheckpoint::Mtp(ExportedDraftCheckpoint {
            position: 126,
            tail: ExportedDraftTail::Trailing {
                pending: None,
                open: Some(ExportedOpenFeature::Boundary),
            },
            skipped: 0,
        });

        let mut store = DiskPrefixStore::open(cfg.clone()).unwrap();
        assert!(store
            .save_exported(
                key.clone(),
                CachePoint::PromptBoundary,
                &exported_state,
                exported_method.clone(),
                Instant::now(),
            )
            .unwrap());
        assert_eq!(store.len(), 1);
        // Deduplication skips redundant write for identical key + subsuming method.
        assert!(!store
            .save_exported(
                key,
                CachePoint::PromptBoundary,
                &exported_state,
                exported_method.clone(),
                Instant::now(),
            )
            .unwrap());
        drop(store);

        // Fresh process reopen: index loads from headers and matches a longer continuation prompt.
        let mut reopened = DiskPrefixStore::open(cfg.clone()).unwrap();
        assert_eq!(reopened.len(), 1);
        let mut turn2 = prompt.clone();
        turn2.extend((0..32).map(|i| TokenId(500 + i)));
        let layout2 = InputLayout::new(turn2.len(), Vec::new()).unwrap();
        let coords2 = PromptCoordinates::linear(turn2.len()).unwrap();
        let path2 = PrefixPath::new(None, &turn2, &[], &layout2, &coords2, MethodChoice::Mtp { proposals: 8 });

        let hit = reopened
            .find_deeper(path2, turn2.len(), 0)
            .expect("prefix hit across restart");
        assert_eq!(hit.position(), 127);
        // RAM already having >= 127 skips disk.
        assert!(reopened.find_deeper(path2, turn2.len(), 127).is_none());

        let loaded = reopened.load(hit).unwrap();
        assert_eq!(loaded.position, 127);
        assert_eq!(loaded.state, exported_state);
        assert_eq!(loaded.method, exported_method);

        // Corrupt a payload byte on disk: load must fail cleanly and unlink the corrupt entry.
        let ckpt_path = reopened
            .index
            .lock()
            .unwrap()
            .entries[0]
            .path
            .clone();
        let mut raw = fs::read(&ckpt_path).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0xFF;
        fs::write(&ckpt_path, &raw).unwrap();
        let err = reopened.load(hit).unwrap_err();
        assert!(err.contains("CRC-32"), "expected CRC error, got: {err}");
        assert_eq!(reopened.len(), 0);
        assert!(!ckpt_path.exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn lru_eviction_respects_disk_budget() {
        let root = temp_dir("lru");
        let cfg = DiskPrefixConfig::for_partition(
            root.clone(),
            [0xAA; 32],
            [0xBB; 32],
            12_000,
            MIN_PREFIX_HIT,
        );
        let mut store = DiskPrefixStore::open(cfg).unwrap();
        for seed in 0..3u8 {
            let prompt: Vec<TokenId> = (0..65)
                .map(|i| TokenId((seed as u32) * 1000 + i + 1))
                .collect();
            let layout = InputLayout::new(prompt.len(), Vec::new()).unwrap();
            let coords = PromptCoordinates::linear(prompt.len()).unwrap();
            let path = PrefixPath::new(None, &prompt, &[], &layout, &coords, MethodChoice::Plain);
            let state = sample_export(&prompt[..64], [0xBB; 32], seed);
            store
                .save_exported(
                    path.key(64),
                    CachePoint::PromptBoundary,
                    &state,
                    ExportedMethodCheckpoint::Plain,
                    Instant::now(),
                )
                .unwrap();
        }
        assert!(store.total_bytes() <= 12_000);
        assert!(store.len() >= 1 && store.len() < 3);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn from_cache_dir_places_checkpoints_beside_kernels_store() {
        let model = [0x11; 32];
        let layout = [0x22; 32];
        // Opt-in by default: `from_cache_dir` returns None unless
        // `MAGNITUDE_PREFIX_CACHE_ENABLE` is explicitly truthy.
        if !env_truthy("MAGNITUDE_PREFIX_CACHE_ENABLE") {
            assert!(
                DiskPrefixConfig::from_cache_dir(
                    Path::new("/tmp/magnitude-cache/kernels"),
                    model,
                    layout,
                )
                .is_none(),
                "persistent SSD prefix cache must be opt-in by default"
            );
        }
        let cfg_kernels = DiskPrefixConfig::from_cache_dir_enabled(
            Path::new("/tmp/magnitude-cache/kernels"),
            model,
            layout,
        )
        .unwrap();
        assert_eq!(
            cfg_kernels.base_dir,
            Path::new("/tmp/magnitude-cache/prefix_checkpoints"),
            "checkpoints must live beside `kernels/` so seismic_io::Store sweeps never delete them"
        );
        assert_eq!(
            cfg_kernels.root.parent().unwrap(),
            Path::new("/tmp/magnitude-cache/prefix_checkpoints"),
        );

        let cfg_custom = DiskPrefixConfig::from_cache_dir_enabled(
            Path::new("/tmp/custom-root"),
            model,
            layout,
        )
        .unwrap();
        assert_eq!(
            cfg_custom.root.parent().unwrap(),
            Path::new("/tmp/custom-root/prefix_checkpoints")
        );
    }

    #[test]
    fn write_policy_gates_small_deltas_and_tracks_persisted_coverage() {
        let root = temp_dir("delta-policy");
        let model_id = [0x44u8; 32];
        let layout_fp = [0x55u8; 32];
        let cfg = DiskPrefixConfig::for_partition(
            root.clone(),
            model_id,
            layout_fp,
            64 << 20,
            MIN_PREFIX_HIT,
        );
        let mut store = DiskPrefixStore::open(cfg)
            .unwrap()
            .with_write_policy(64, 256);

        let tokens: Vec<TokenId> = (0..512).map(|i| TokenId(i + 1)).collect();
        let layout = InputLayout::new(tokens.len(), Vec::new()).unwrap();
        let coords = PromptCoordinates::linear(tokens.len()).unwrap();
        let path = PrefixPath::new(None, &tokens, &[], &layout, &coords, MethodChoice::Plain);

        // Initial cold boundary at 128 (< 256, no ancestor on disk): allowed!
        let k128 = path.key(128);
        let s128 = sample_export(&tokens[..128], layout_fp, 0x11);
        assert!(store
            .save_exported(
                k128.clone(),
                CachePoint::Terminal,
                &s128,
                ExportedMethodCheckpoint::Plain,
                Instant::now(),
            )
            .unwrap());
        assert_eq!(store.len(), 1);

        // +10 tokens Terminal (< min_delta 64): skipped!
        let k138 = path.key(138);
        let s138 = sample_export(&tokens[..138], layout_fp, 0x22);
        assert!(!store
            .save_exported(
                k138.clone(),
                CachePoint::Terminal,
                &s138,
                ExportedMethodCheckpoint::Plain,
                Instant::now(),
            )
            .unwrap());
        // Yet `persisted_coverage_for(k138)` reports the 128-token ancestor + 10 uncovered tokens.
        let (disk_bytes, uncovered) = store.persisted_coverage_for(&k138).expect("ancestor covered");
        assert!(disk_bytes > 0);
        assert_eq!(uncovered, 10);

        // +100 tokens PromptBoundary (< boundary_delta 256): skipped!
        let k228 = path.key(228);
        let s228 = sample_export(&tokens[..228], layout_fp, 0x33);
        assert!(!store
            .save_exported(
                k228.clone(),
                CachePoint::PromptBoundary,
                &s228,
                ExportedMethodCheckpoint::Plain,
                Instant::now(),
            )
            .unwrap());
        // Same +100 tokens as Terminal (>= min_delta 64): saved!
        assert!(store
            .save_exported(
                k228,
                CachePoint::Terminal,
                &s228,
                ExportedMethodCheckpoint::Plain,
                Instant::now(),
            )
            .unwrap());
        assert_eq!(store.len(), 2);

        let _ = fs::remove_dir_all(&root);
    }

    /// Build a deterministic multi-plane checkpoint where every row `r` has
    /// unique bytes determined solely by `r`, mimicking append-only causal KV
    /// across multi-turn continuations (rows `0..pos1` are byte-identical in
    /// Turn 1 and Turn 2).
    fn causal_kv_export(tokens: &[TokenId], fp: [u8; 32], bank_tag: u8) -> ExportedResumeState {
        let rows = tokens.len();
        let rb0 = 64usize;
        let rb1 = 32usize;
        let mut p0 = vec![0u8; rows * rb0];
        let mut p1 = vec![0u8; rows * rb1];
        for r in 0..rows {
            let seed = (r as u32).wrapping_mul(2654435761);
            for b in 0..rb0 {
                p0[r * rb0 + b] = ((seed >> ((b % 4) * 8)) as u8).wrapping_add(b as u8);
            }
            for b in 0..rb1 {
                p1[r * rb1 + b] = (((seed ^ 0xA5A5_5A5A) >> ((b % 4) * 8)) as u8).wrapping_add(b as u8);
            }
        }
        ExportedResumeState {
            target: ExportedCheckpoint {
                layout_fingerprint: fp,
                position: rows,
                history_start: 0,
                tape: 0,
                domains: vec![ExportedHistoryDomain {
                    start: 0,
                    row_count: rows,
                    planes: vec![p0, p1],
                }],
                bank: Some(vec![vec![bank_tag; 4096]]),
            },
            head: None,
            boundary: Some(vec![bank_tag ^ 0x33; 64]),
            tokens: tokens.to_vec(),
        }
    }

    #[test]
    fn v2_chunked_kv_deduplicates_across_turns_and_gc_on_eviction() {
        let root = temp_dir("v2-chunks");
        let model_id = [0x66u8; 32];
        let layout_fp = [0x77u8; 32];
        let cfg = DiskPrefixConfig::for_partition(
            root.clone(),
            model_id,
            layout_fp,
            64 << 20,
            MIN_PREFIX_HIT,
        );

        let tokens: Vec<TokenId> = (0..1700).map(|i| TokenId(i + 1)).collect();
        let layout = InputLayout::new(tokens.len(), Vec::new()).unwrap();
        let coords = PromptCoordinates::linear(tokens.len()).unwrap();
        let path = PrefixPath::new(None, &tokens, &[], &layout, &coords, MethodChoice::Plain);

        let mut store = DiskPrefixStore::open(cfg.clone()).unwrap();

        // Turn 1: 1200 tokens -> 2 immutable 512-row super-blocks + 176-row inline tail + bank.
        let s1 = causal_kv_export(&tokens[..1200], layout_fp, 0x11);
        assert!(store
            .save_exported(
                path.key(1200),
                CachePoint::Terminal,
                &s1,
                ExportedMethodCheckpoint::Plain,
                Instant::now(),
            )
            .unwrap());
        let bytes_after_t1 = store.total_bytes();
        let chunks_dir = root.join(CHUNK_DIR);
        let chunk_count = || -> usize {
            fs::read_dir(&chunks_dir)
                .map(|rd| {
                    rd.filter_map(Result::ok)
                        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some(CHUNK_EXTENSION))
                        .count()
                })
                .unwrap_or(0)
        };
        assert_eq!(chunk_count(), 2, "1200 rows must emit exactly two 512-row super-blocks");

        // Turn 2: 1600 tokens sharing rows 0..1200 -> reuses BOTH earlier super-blocks,
        // writes ONLY 1 new super-block (rows 1024..1536) + 64-row tail + bank!
        let s2 = causal_kv_export(&tokens[..1600], layout_fp, 0x22);
        assert!(store
            .save_exported(
                path.key(1600),
                CachePoint::Terminal,
                &s2,
                ExportedMethodCheckpoint::Plain,
                Instant::now(),
            )
            .unwrap());
        let bytes_after_t2 = store.total_bytes();
        let delta_t2 = bytes_after_t2.saturating_sub(bytes_after_t1);
        assert_eq!(chunk_count(), 3, "1600 rows must reuse 2 chunks and add only 1 new chunk");
        assert!(
            delta_t2 < bytes_after_t1,
            "deduplicated Turn 2 delta ({delta_t2}) must be strictly smaller than full Turn 1 ({bytes_after_t1})"
        );
        drop(store);

        // Drop an orphan `.magblk` and `.tmp.` file into `chunks/` to verify startup sweep.
        let orphan_blk = chunks_dir.join(format!("{}.{CHUNK_EXTENSION}", "ab".repeat(32)));
        let orphan_tmp = chunks_dir.join("stale.tmp.999.1");
        fs::write(&orphan_blk, b"orphan").unwrap();
        fs::write(&orphan_tmp, b"partial").unwrap();

        // Reopen fresh store: both checkpoints reload 100% bit-exact, orphans swept!
        let mut reopened = DiskPrefixStore::open(cfg.clone()).unwrap();
        assert_eq!(reopened.len(), 2);
        assert!(!orphan_blk.exists(), "orphan .magblk must be swept on open");
        assert!(!orphan_tmp.exists(), "orphan .tmp must be swept on open");
        assert_eq!(chunk_count(), 3);

        let hit1 = reopened.find_deeper(path, 1201, 0).expect("hit turn 1");
        assert_eq!(hit1.position(), 1200);
        let loaded1 = reopened.load(hit1).unwrap();
        assert_eq!(loaded1.state, s1, "Turn 1 reload must be bit-exact");

        let hit2 = reopened.find_deeper(path, 1601, 0).expect("hit turn 2");
        assert_eq!(hit2.position(), 1600);
        let loaded2 = reopened.load(hit2).unwrap();
        assert_eq!(loaded2.state, s2, "Turn 2 reload must be bit-exact");

        // Evict Turn 1 (budget forcing 1 eviction): shared chunks MUST stay alive for Turn 2!
        let budget_for_one = bytes_after_t2 - 1;
        {
            let mut idx = reopened.index.lock().unwrap();
            let policy = EvictionPolicy {
                max_bytes: budget_for_one,
                ttl_seconds: 0,
                free_space_floor_bytes: 0,
                free_space_floor_percent: 0,
            };
            idx.enforce_budget(&root, policy, now_unix_secs());
            assert_eq!(idx.entries.len(), 1);
            assert_eq!(idx.entries[0].position(), 1600, "newer Turn 2 survives eviction");
        }
        assert_eq!(chunk_count(), 3, "all 3 chunks still referenced by Turn 2");
        let hit2_after = reopened.find_deeper(path, 1601, 0).expect("Turn 2 still indexed");
        assert_eq!(reopened.load(hit2_after).unwrap().state, s2, "Turn 2 still bit-exact after Turn 1 eviction");

        // Corrupt one chunk byte on disk: load must fail with CRC-32 error and clean up all unreferenced chunks.
        let one_chunk = fs::read_dir(&chunks_dir)
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| e.path())
            .find(|p| p.extension().and_then(|s| s.to_str()) == Some(CHUNK_EXTENSION))
            .expect("chunk file");
        let mut raw = fs::read(&one_chunk).unwrap();
        raw[0] ^= 0xFF;
        fs::write(&one_chunk, &raw).unwrap();
        let err = reopened.load(hit2_after).unwrap_err();
        assert!(err.contains("CRC-32"), "expected chunk CRC-32 mismatch, got: {err}");
        assert_eq!(reopened.len(), 0);
        assert_eq!(reopened.total_bytes(), 0);
        assert_eq!(chunk_count(), 0, "all unreferenced chunks unlinked once last manifest removed");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn v1_legacy_checkpoint_remains_readable_alongside_v2() {
        let root = temp_dir("v1-compat");
        let model_id = [0x88u8; 32];
        let layout_fp = [0x99u8; 32];
        let cfg = DiskPrefixConfig::for_partition(
            root.clone(),
            model_id,
            layout_fp,
            64 << 20,
            MIN_PREFIX_HIT,
        );

        let tokens: Vec<TokenId> = (0..128).map(|i| TokenId(i + 10)).collect();
        let layout = InputLayout::new(tokens.len(), Vec::new()).unwrap();
        let coords = PromptCoordinates::linear(tokens.len()).unwrap();
        let path = PrefixPath::new(None, &tokens, &[], &layout, &coords, MethodChoice::Plain);
        let key = path.key(127);
        let state = sample_export(&tokens[..127], layout_fp, 0x42);

        // Manually write a v1 (`MAGPCKC1`) monolithic checkpoint file on disk.
        let header = DiskEntryHeaderV1 {
            model_identity: model_id,
            layout_fingerprint: layout_fp,
            point: CachePoint::Terminal,
            key: key.clone(),
            method: ExportedMethodCheckpoint::Plain,
        };
        let header_bytes = postcard::to_allocvec(&header).unwrap();
        let mut payload_bytes = Vec::new();
        state.write_to(&mut payload_bytes).unwrap();
        let mut preamble = [0u8; PREAMBLE_BYTES as usize];
        preamble[0..8].copy_from_slice(FILE_MAGIC_V1);
        preamble[8..16].copy_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        preamble[16..24].copy_from_slice(&(payload_bytes.len() as u64).to_le_bytes());
        preamble[24..28].copy_from_slice(&crc32(&header_bytes).to_le_bytes());
        preamble[28..32].copy_from_slice(&crc32(&payload_bytes).to_le_bytes());
        let v1_path = root.join(format!("legacy.{FILE_EXTENSION}"));
        let mut file = File::create(&v1_path).unwrap();
        file.write_all(&preamble).unwrap();
        file.write_all(&header_bytes).unwrap();
        file.write_all(&payload_bytes).unwrap();
        drop(file);

        let mut store = DiskPrefixStore::open(cfg).unwrap();
        assert_eq!(store.len(), 1);
        let hit = store.find_deeper(path, 128, 0).expect("v1 hit");
        assert_eq!(store.load(hit).unwrap().state, state);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn has_exact_persisted_and_default_min_persist_tokens() {
        // Default min_tokens from `from_cache_dir_enabled` (when env unset)
        // skips tiny prompts (< DEFAULT_MIN_PERSIST_TOKENS = 2048).
        if std::env::var_os("MAGNITUDE_PREFIX_CACHE_MIN_TOKENS").is_none() {
            let cfg = DiskPrefixConfig::from_cache_dir_enabled(
                Path::new("/tmp/magnitude-default-min-tokens"),
                [0x11; 32],
                [0x22; 32],
            )
            .unwrap();
            assert_eq!(cfg.min_tokens, DEFAULT_MIN_PERSIST_TOKENS);
            assert_eq!(DEFAULT_MIN_PERSIST_TOKENS, 2048);
        }

        let root = temp_dir("exact-persisted");
        let model_id = [0xAA; 32];
        let layout_fp = [0xBB; 32];
        let cfg = DiskPrefixConfig::for_partition(
            root.clone(),
            model_id,
            layout_fp,
            64 << 20,
            MIN_PREFIX_HIT,
        );
        let mut store = DiskPrefixStore::open(cfg).unwrap();

        let tokens: Vec<TokenId> = (0..512).map(|i| TokenId(i + 1)).collect();
        let layout = InputLayout::new(tokens.len(), Vec::new()).unwrap();
        let coords = PromptCoordinates::linear(tokens.len()).unwrap();
        let path = PrefixPath::new(None, &tokens, &[], &layout, &coords, MethodChoice::Plain);

        let k256 = path.key(256);
        let k320 = path.key(320);
        assert!(!store.has_exact_persisted(&k256));
        assert!(!store.has_exact_persisted(&k320));

        let s256 = sample_export(&tokens[..256], layout_fp, 0x33);
        assert!(store
            .save_exported(
                k256.clone(),
                CachePoint::Terminal,
                &s256,
                ExportedMethodCheckpoint::Plain,
                Instant::now(),
            )
            .unwrap());
        assert!(store.has_exact_persisted(&k256));
        assert!(!store.has_exact_persisted(&k320), "longer uncovered prefix is not exact-persisted");
        assert!(!store.has_exact_persisted(&path.key(128)), "shorter prefix is not exact-persisted");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn partition_cache_salt_isolates_entries_and_chunks_across_reopen() {
        let root = temp_dir("partition-salt");
        let model_id = [0xC1u8; 32];
        let layout_fp = [0xD2u8; 32];
        let cfg = DiskPrefixConfig::for_partition(
            root.clone(),
            model_id,
            layout_fp,
            64 << 20,
            MIN_PREFIX_HIT,
        );

        // 600 tokens crosses CHUNK_ROWS (512) so V2 emits content-addressed chunks too.
        let tokens: Vec<TokenId> = (0..640).map(|i| TokenId(i + 1)).collect();
        let layout = InputLayout::new(tokens.len(), Vec::new()).unwrap();
        let coords = PromptCoordinates::linear(tokens.len()).unwrap();
        let salt_a: Arc<str> = Arc::from("tenant-alpha");
        let salt_b: Arc<str> = Arc::from("tenant-beta");
        let salt_c: Arc<str> = Arc::from("tenant-gamma");

        let path_none = PrefixPath::new(None, &tokens, &[], &layout, &coords, MethodChoice::Plain);
        let path_a = PrefixPath::new(Some(&salt_a), &tokens, &[], &layout, &coords, MethodChoice::Plain);
        let path_b = PrefixPath::new(Some(&salt_b), &tokens, &[], &layout, &coords, MethodChoice::Plain);
        let path_c = PrefixPath::new(Some(&salt_c), &tokens, &[], &layout, &coords, MethodChoice::Plain);

        let state_none = causal_kv_export(&tokens[..600], layout_fp, 0x01);
        let state_a = causal_kv_export(&tokens[..600], layout_fp, 0x0A);
        let state_b = causal_kv_export(&tokens[..600], layout_fp, 0x0B);

        let mut store = DiskPrefixStore::open(cfg.clone()).unwrap();
        assert!(store
            .save_exported(
                path_none.key(600),
                CachePoint::Terminal,
                &state_none,
                ExportedMethodCheckpoint::Plain,
                Instant::now(),
            )
            .unwrap());
        assert!(store
            .save_exported(
                path_a.key(600),
                CachePoint::Terminal,
                &state_a,
                ExportedMethodCheckpoint::Plain,
                Instant::now(),
            )
            .unwrap());
        assert!(store
            .save_exported(
                path_b.key(600),
                CachePoint::Terminal,
                &state_b,
                ExportedMethodCheckpoint::Plain,
                Instant::now(),
            )
            .unwrap());
        assert_eq!(store.len(), 3, "distinct cache_salt partitions must not collide on disk");

        // Each partition hashes its own chunk digest so partitions never share `.magblk` files.
        let chunk_files = fs::read_dir(root.join(CHUNK_DIR))
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some(CHUNK_EXTENSION))
            .count();
        assert_eq!(chunk_files, 3, "each partition must isolate its V2 KV super-blocks");
        drop(store);

        // Reopen fresh store and verify strict isolation on lookup & restore.
        let mut reopened = DiskPrefixStore::open(cfg).unwrap();
        assert_eq!(reopened.len(), 3);

        let hit_none = reopened.find_deeper(path_none, 640, 0).expect("unpartitioned hit");
        assert_eq!(reopened.load(hit_none).unwrap().state, state_none);

        let hit_a = reopened.find_deeper(path_a, 640, 0).expect("salt_a hit");
        assert_eq!(reopened.load(hit_a).unwrap().state, state_a);

        let hit_b = reopened.find_deeper(path_b, 640, 0).expect("salt_b hit");
        assert_eq!(reopened.load(hit_b).unwrap().state, state_b);

        assert!(
            reopened.find_deeper(path_c, 640, 0).is_none(),
            "unrelated cache_salt must never hit another partition's checkpoint"
        );
        assert_eq!(reopened.deepest(path_c, 640), 0);
        assert_eq!(reopened.shared_boundary(path_c), 0);
        assert!(!reopened.has_exact_persisted(&path_c.key(600)));
        assert!(reopened.persisted_coverage_for(&path_c.key(600)).is_none());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn opt_in_disabled_by_default_and_high_caps_supported() {
        let model = [0x12; 32];
        let layout = [0x34; 32];
        if !env_truthy("MAGNITUDE_PREFIX_CACHE_ENABLE") {
            assert!(
                DiskPrefixConfig::from_cache_dir(Path::new("/tmp/magnitude-optin"), model, layout)
                    .is_none(),
                "cache must remain disabled unless MAGNITUDE_PREFIX_CACHE_ENABLE is set"
            );
        }
        if std::env::var_os("MAGNITUDE_PREFIX_CACHE_MAX_MB").is_none()
            && std::env::var_os("MAGNITUDE_PREFIX_CACHE_MIN_TOKENS").is_none()
            && std::env::var_os("MAGNITUDE_PREFIX_CACHE_MIN_PREFILL_MS").is_none()
            && std::env::var_os("MAGNITUDE_PREFIX_CACHE_TTL_DAYS").is_none()
            && std::env::var_os("MAGNITUDE_PREFIX_CACHE_FREE_FLOOR_MB").is_none()
            && std::env::var_os("MAGNITUDE_PREFIX_CACHE_IDLE_SECS").is_none()
        {
            let cfg = DiskPrefixConfig::from_cache_dir_enabled(
                Path::new("/tmp/magnitude-optin"),
                model,
                layout,
            )
            .unwrap();
            assert_eq!(cfg.max_bytes, DEFAULT_MAX_DISK_BYTES);
            assert_eq!(cfg.min_tokens, DEFAULT_MIN_PERSIST_TOKENS);
            assert_eq!(cfg.min_prefill_seconds, DEFAULT_MIN_PREFILL_SECONDS);
            assert_eq!(cfg.min_seconds_per_gib, DEFAULT_MIN_SECONDS_PER_GIB);
            assert_eq!(cfg.ttl_seconds, DEFAULT_TTL_SECONDS);
            assert_eq!(cfg.free_space_floor_bytes, DEFAULT_FREE_SPACE_FLOOR_BYTES);
            assert_eq!(cfg.free_space_floor_percent, DEFAULT_FREE_SPACE_FLOOR_PERCENT);
            assert_eq!(cfg.idle_flush_seconds, DEFAULT_IDLE_FLUSH_SECONDS);
        }

        // Large user-configured caps (e.g. 50 GiB for multi-workspace setups)
        // must be accepted without any artificial upper ceiling.
        let large_cap = 50u64 << 30;
        let root = temp_dir("high-cap");
        let cfg = DiskPrefixConfig::for_partition(root.clone(), model, layout, large_cap, 2048);
        let store = DiskPrefixStore::open(cfg).unwrap();
        assert_eq!(store.config().max_bytes, large_cap);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn compute_cost_admission_gate_filters_cheap_and_low_payoff_writes() {
        let root = temp_dir("compute-gate");
        let model_id = [0x21u8; 32];
        let layout_fp = [0x43u8; 32];
        let cfg = DiskPrefixConfig::for_partition(
            root.clone(),
            model_id,
            layout_fp,
            64 << 20,
            DEFAULT_MIN_PERSIST_TOKENS,
        )
        .with_compute_gate(DEFAULT_MIN_PREFILL_SECONDS, DEFAULT_MIN_SECONDS_PER_GIB);
        let mut store = DiskPrefixStore::open(cfg).unwrap();

        // Fast prefill (< 3.0 s) is rejected even above min_tokens.
        assert!(!store.admits_candidate(2048, Some(1.2), Some(150 << 20)));
        // Low payoff ratio (3.5 s / 0.5 GiB = 7.0 s/GiB < 10.0 s/GiB) is rejected.
        assert!(!store.admits_candidate(4096, Some(3.5), Some(512 << 20)));
        // Expensive prefill with strong payoff (20 s / ~0.15 GiB = 136 s/GiB) is admitted.
        assert!(store.admits_candidate(1024, Some(20.0), Some(150 << 20)));
        // When pricing is unavailable, falls back to min_tokens (2048).
        assert!(!store.admits_candidate(1024, None, None));
        assert!(store.admits_candidate(2048, None, None));

        // End-to-end check on `save_exported_with_meta`: cheap prompt skipped,
        // expensive prompt written.
        let tokens: Vec<TokenId> = (0..128).map(|i| TokenId(i + 1)).collect();
        let layout = InputLayout::new(tokens.len(), Vec::new()).unwrap();
        let coords = PromptCoordinates::linear(tokens.len()).unwrap();
        let path = PrefixPath::new(None, &tokens, &[], &layout, &coords, MethodChoice::Plain);
        let state = sample_export(&tokens[..127], layout_fp, 0x77);
        assert!(!store
            .save_exported_with_meta(
                path.key(127),
                CachePoint::Terminal,
                &state,
                ExportedMethodCheckpoint::Plain,
                Some(0.8),
                0,
                Instant::now(),
            )
            .unwrap());
        assert_eq!(store.len(), 0);
        assert!(store
            .save_exported_with_meta(
                path.key(127),
                CachePoint::Terminal,
                &state,
                ExportedMethodCheckpoint::Plain,
                Some(12.0),
                0,
                Instant::now(),
            )
            .unwrap());
        assert_eq!(store.len(), 1);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn global_budget_and_value_aware_eviction_preserve_daily_high_value_anchors() {
        let base = temp_dir("global-value");
        let part_a = base.join("model-a");
        let part_b = base.join("model-b");
        let layout_fp = [0x55u8; 32];

        // 1. Seed Model A with two independent anchors of equal byte size:
        //    - Nightly high-value anchor (80 s saved prefill), backdated 24 hours;
        //    - Cheap fresh entry (0.5 s saved prefill), written right now.
        let cfg_a = DiskPrefixConfig::for_partition(
            part_a.clone(),
            [0xA1; 32],
            layout_fp,
            64 << 20,
            MIN_PREFIX_HIT,
        )
        .with_base_dir(base.clone());
        let mut store_a = DiskPrefixStore::open(cfg_a.clone()).unwrap();

        let nightly_tokens: Vec<TokenId> = (0..128).map(|i| TokenId(10_000 + i)).collect();
        let cheap_tokens: Vec<TokenId> = (0..128).map(|i| TokenId(20_000 + i)).collect();
        let layout = InputLayout::new(128, Vec::new()).unwrap();
        let coords = PromptCoordinates::linear(128).unwrap();
        let nightly_path =
            PrefixPath::new(None, &nightly_tokens, &[], &layout, &coords, MethodChoice::Plain);
        let cheap_path =
            PrefixPath::new(None, &cheap_tokens, &[], &layout, &coords, MethodChoice::Plain);
        let nightly_state = sample_export(&nightly_tokens[..127], layout_fp, 0x11);
        let cheap_state = sample_export(&cheap_tokens[..127], layout_fp, 0x22);

        assert!(store_a
            .save_exported_with_meta(
                nightly_path.key(127),
                CachePoint::PromptBoundary,
                &nightly_state,
                ExportedMethodCheckpoint::Plain,
                Some(80.0),
                0,
                Instant::now(),
            )
            .unwrap());
        let nightly_file = store_a.index.lock().unwrap().entries[0].path.clone();
        let one_entry_bytes = store_a.total_bytes();
        assert!(store_a
            .save_exported_with_meta(
                cheap_path.key(127),
                CachePoint::PromptBoundary,
                &cheap_state,
                ExportedMethodCheckpoint::Plain,
                Some(0.5),
                0,
                Instant::now(),
            )
            .unwrap());
        assert_eq!(store_a.len(), 2);
        drop(store_a);

        // Backdate the nightly anchor by 24 hours: with a 7-day recency half-life,
        // it retains ~90.6% of its 80 s value (~72.5 s) and must easily beat the
        // brand-new 0.5 s entry.
        let one_day_ago = SystemTime::now() - Duration::from_secs(86_400);
        fs::OpenOptions::new()
            .write(true)
            .open(&nightly_file)
            .unwrap()
            .set_modified(one_day_ago)
            .unwrap();

        // 2. Open Model B under the same `base_dir` with a global budget that holds
        //    only 2 entries total across both models (plus tiny headroom).
        let global_cap = one_entry_bytes * 2 + 1024;
        let cfg_b = DiskPrefixConfig::for_partition(
            part_b.clone(),
            [0xB2; 32],
            layout_fp,
            global_cap,
            MIN_PREFIX_HIT,
        )
        .with_base_dir(base.clone());
        let mut store_b = DiskPrefixStore::open(cfg_b).unwrap();
        assert_eq!(store_b.len(), 0);
        assert!(
            store_b.global_total_bytes() >= one_entry_bytes * 2,
            "Model B must account for sibling Model A bytes in global total"
        );

        // Save a linear Terminal chain in Model B (pos 96, then pos 127):
        // - Adding pos 96 pushes global total over 2 entries -> evicts Model A's
        //   cheap 0.5 s entry, while keeping Model A's 24h-old 80 s nightly anchor!
        // - Adding pos 127 (deeper Terminal on same lineage) supersedes pos 96 ->
        //   Priority 1 evicts superseded pos 96 first, still preserving Model A's
        //   nightly anchor!
        let b_tokens: Vec<TokenId> = (0..128).map(|i| TokenId(30_000 + i)).collect();
        let b_path = PrefixPath::new(None, &b_tokens, &[], &layout, &coords, MethodChoice::Plain);
        let b_state_96 = sample_export(&b_tokens[..96], layout_fp, 0x33);
        let b_state_127 = sample_export(&b_tokens[..127], layout_fp, 0x44);

        assert!(store_b
            .save_exported_with_meta(
                b_path.key(96),
                CachePoint::Terminal,
                &b_state_96,
                ExportedMethodCheckpoint::Plain,
                Some(30.0),
                0,
                Instant::now(),
            )
            .unwrap());
        assert!(store_b.global_total_bytes() <= global_cap);

        assert!(store_b
            .save_exported_with_meta(
                b_path.key(127),
                CachePoint::Terminal,
                &b_state_127,
                ExportedMethodCheckpoint::Plain,
                Some(40.0),
                0,
                Instant::now(),
            )
            .unwrap());
        assert!(store_b.global_total_bytes() <= global_cap);
        assert_eq!(
            store_b.len(),
            1,
            "superseded linear Terminal ancestor (96) must be evicted before foreign nightly anchor"
        );
        assert_eq!(store_b.index.lock().unwrap().entries[0].position(), 127);
        drop(store_b);

        // 3. Reopen Model A: verify the 24h-old nightly anchor survived intact
        //    while the cheap fresh entry was evicted!
        let mut reopened_a = DiskPrefixStore::open(cfg_a).unwrap();
        assert_eq!(reopened_a.len(), 1);
        let hit = reopened_a
            .find_deeper(nightly_path, 128, 0)
            .expect("24-hour-old nightly high-value anchor must survive");
        assert_eq!(reopened_a.load(hit).unwrap().state, nightly_state);
        assert!(
            reopened_a.find_deeper(cheap_path, 128, 0).is_none(),
            "cheap entry must have been evicted first"
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn ttl_expiry_sweeps_old_active_and_foreign_entries_on_open() {
        let base = temp_dir("ttl-sweep");
        let part_a = base.join("model-a");
        let part_b = base.join("model-b");
        let layout_fp = [0x66u8; 32];

        let tokens_a: Vec<TokenId> = (0..640).map(|i| TokenId(1000 + i)).collect();
        let tokens_b_old: Vec<TokenId> = (0..640).map(|i| TokenId(2000 + i)).collect();
        let tokens_b_fresh: Vec<TokenId> = (0..640).map(|i| TokenId(3000 + i)).collect();
        let layout = InputLayout::new(640, Vec::new()).unwrap();
        let coords = PromptCoordinates::linear(640).unwrap();
        let path_a = PrefixPath::new(None, &tokens_a, &[], &layout, &coords, MethodChoice::Plain);
        let path_b_old =
            PrefixPath::new(None, &tokens_b_old, &[], &layout, &coords, MethodChoice::Plain);
        let path_b_fresh =
            PrefixPath::new(None, &tokens_b_fresh, &[], &layout, &coords, MethodChoice::Plain);

        // Save 1 entry in Model A (600 tokens -> emits V2 chunk too) and backdate > 14 days.
        let cfg_a = DiskPrefixConfig::for_partition(
            part_a.clone(),
            [0x1A; 32],
            layout_fp,
            64 << 20,
            MIN_PREFIX_HIT,
        )
        .with_base_dir(base.clone())
        .with_ttl_seconds(DEFAULT_TTL_SECONDS);
        let mut store_a = DiskPrefixStore::open(cfg_a).unwrap();
        let state_a = causal_kv_export(&tokens_a[..600], layout_fp, 0x0A);
        assert!(store_a
            .save_exported(
                path_a.key(600),
                CachePoint::Terminal,
                &state_a,
                ExportedMethodCheckpoint::Plain,
                Instant::now(),
            )
            .unwrap());
        let file_a = store_a.index.lock().unwrap().entries[0].path.clone();
        drop(store_a);

        // Save 2 entries in Model B (one old, one fresh).
        let cfg_b = DiskPrefixConfig::for_partition(
            part_b.clone(),
            [0x2B; 32],
            layout_fp,
            64 << 20,
            MIN_PREFIX_HIT,
        )
        .with_base_dir(base.clone())
        .with_ttl_seconds(DEFAULT_TTL_SECONDS);
        let mut store_b = DiskPrefixStore::open(cfg_b.clone()).unwrap();
        let state_b_old = causal_kv_export(&tokens_b_old[..600], layout_fp, 0x0B);
        let state_b_fresh = causal_kv_export(&tokens_b_fresh[..600], layout_fp, 0x0C);
        assert!(store_b
            .save_exported(
                path_b_old.key(600),
                CachePoint::Terminal,
                &state_b_old,
                ExportedMethodCheckpoint::Plain,
                Instant::now(),
            )
            .unwrap());
        let file_b_old = store_b.index.lock().unwrap().entries[0].path.clone();
        assert!(store_b
            .save_exported(
                path_b_fresh.key(600),
                CachePoint::Terminal,
                &state_b_fresh,
                ExportedMethodCheckpoint::Plain,
                Instant::now(),
            )
            .unwrap());
        drop(store_b);

        // Backdate `file_a` (foreign) and `file_b_old` (active) by 15 days.
        let expired = SystemTime::now() - Duration::from_secs(15 * 86_400);
        for old_file in [&file_a, &file_b_old] {
            fs::OpenOptions::new()
                .write(true)
                .open(old_file)
                .unwrap()
                .set_modified(expired)
                .unwrap();
        }

        // Reopen Model B: TTL sweep must delete BOTH expired active and expired foreign
        // entries (plus their orphan V2 chunks) while keeping the fresh entry intact.
        let mut reopened_b = DiskPrefixStore::open(cfg_b).unwrap();
        assert_eq!(reopened_b.len(), 1);
        assert!(!file_b_old.exists(), "expired active entry must be deleted");
        assert!(!file_a.exists(), "expired foreign entry must be deleted");
        assert_eq!(
            reopened_b.global_total_bytes(),
            reopened_b.total_bytes(),
            "expired foreign partition bytes must drop to zero"
        );
        let hit = reopened_b
            .find_deeper(path_b_fresh, 640, 0)
            .expect("fresh entry survives TTL sweep");
        assert_eq!(reopened_b.load(hit).unwrap().state, state_b_fresh);

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn low_free_space_floor_evicts_and_skips_writes_and_enospc_trips_breaker() {
        use std::sync::atomic::{AtomicU64, Ordering};
        let root = temp_dir("free-floor");
        let layout_fp = [0x91u8; 32];
        let avail_bytes = Arc::new(AtomicU64::new(100u64 << 30));
        let total_bytes = Arc::new(AtomicU64::new(500u64 << 30));
        let probe: VolumeSpaceProbe = {
            let a = Arc::clone(&avail_bytes);
            let t = Arc::clone(&total_bytes);
            Arc::new(move |_| Some((a.load(Ordering::Relaxed), t.load(Ordering::Relaxed))))
        };

        let cfg = DiskPrefixConfig::for_partition(
            root.clone(),
            [0x33; 32],
            layout_fp,
            64 << 20,
            MIN_PREFIX_HIT,
        )
        .with_free_space_floor(5u64 << 30, 5);
        let mut store = DiskPrefixStore::open(cfg).unwrap().with_volume_probe(probe);

        let make_prompt = |seed: u32| {
            let tokens: Vec<TokenId> = (0..128).map(|i| TokenId(seed * 1000 + i + 1)).collect();
            let layout = InputLayout::new(tokens.len(), Vec::new()).unwrap();
            let coords = PromptCoordinates::linear(tokens.len()).unwrap();
            let key = PrefixPath::new(None, &tokens, &[], &layout, &coords, MethodChoice::Plain)
                .key(127);
            let state = sample_export(&tokens[..127], layout_fp, seed as u8);
            (key, state)
        };

        // Plenty of free space (100 GiB / 500 GiB, reserve = max(5 GiB, 25 GiB) = 25 GiB): writes succeed.
        let (k1, s1) = make_prompt(1);
        let (k2, s2) = make_prompt(2);
        assert!(store
            .save_exported(k1, CachePoint::Terminal, &s1, ExportedMethodCheckpoint::Plain, Instant::now())
            .unwrap());
        assert!(store
            .save_exported(k2, CachePoint::Terminal, &s2, ExportedMethodCheckpoint::Plain, Instant::now())
            .unwrap());
        assert_eq!(store.len(), 2);

        // Case 1: Volume drops below OS reserve floor (4 GiB < 25 GiB) ->
        // proactively evicts cache to give space back to OS AND skips the new write.
        avail_bytes.store(4u64 << 30, Ordering::Relaxed);
        let (k3, s3) = make_prompt(3);
        assert!(
            !store
                .save_exported(k3.clone(), CachePoint::Terminal, &s3, ExportedMethodCheckpoint::Plain, Instant::now())
                .unwrap(),
            "write must be skipped when volume free space is below reserve floor"
        );
        assert_eq!(
            store.len(),
            0,
            "existing entries must be evicted to relieve low-disk-space pressure"
        );

        // Case 2: Volume is healthy (above reserve) with 1 cached entry (~6 KiB),
        // but remaining headroom above reserve is too small even if we cleared the
        // entire cache -> skip the write WITHOUT wiping the healthy cached entry!
        avail_bytes.store(100u64 << 30, Ordering::Relaxed);
        assert!(store
            .save_exported(k3, CachePoint::Terminal, &s3, ExportedMethodCheckpoint::Plain, Instant::now())
            .unwrap());
        assert_eq!(store.len(), 1);
        let existing_bytes = store.global_total_bytes();
        // Reserve = 5% of 500 GiB = 25 GiB. Set avail = 25 GiB (exactly at reserve),
        // and write an entry larger than `existing_bytes` -> cannot fit even if wiped.
        avail_bytes.store(25u64 << 30, Ordering::Relaxed);
        let big_tokens: Vec<TokenId> = (0..512).map(|i| TokenId(90_000 + i)).collect();
        let big_layout = InputLayout::new(big_tokens.len(), Vec::new()).unwrap();
        let big_coords = PromptCoordinates::linear(big_tokens.len()).unwrap();
        let big_key =
            PrefixPath::new(None, &big_tokens, &[], &big_layout, &big_coords, MethodChoice::Plain)
                .key(511);
        let big_state = sample_export(&big_tokens[..511], layout_fp, 0x99);
        assert!(big_state.payload_bytes() > existing_bytes);
        assert!(!store
            .save_exported(
                big_key,
                CachePoint::Terminal,
                &big_state,
                ExportedMethodCheckpoint::Plain,
                Instant::now(),
            )
            .unwrap());
        assert_eq!(
            store.len(),
            1,
            "healthy cache must not be wiped for a write that still cannot fit above reserve"
        );

        // Case 3: ENOSPC circuit-breaker trims cache by half and pauses writes.
        avail_bytes.store(100u64 << 30, Ordering::Relaxed);
        let (k4, s4) = make_prompt(4);
        assert!(store
            .save_exported(k4, CachePoint::Terminal, &s4, ExportedMethodCheckpoint::Plain, Instant::now())
            .unwrap());
        assert_eq!(store.len(), 2);
        let before_trim = store.global_total_bytes();
        store
            .index
            .lock()
            .unwrap()
            .trip_enospc_breaker(&root, now_unix_secs());
        assert!(store.is_write_paused());
        assert!(store.global_total_bytes() <= before_trim / 2);
        let (k5, s5) = make_prompt(5);
        assert!(
            !store
                .save_exported(k5, CachePoint::Terminal, &s5, ExportedMethodCheckpoint::Plain, Instant::now())
                .unwrap(),
            "writes must be skipped while ENOSPC circuit-breaker cooldown is active"
        );

        // Case 4: `clear_all()` reclaims remaining bytes cleanly.
        let freed = store.clear_all().unwrap();
        assert!(freed > 0);
        assert_eq!(store.global_total_bytes(), 0);
        assert_eq!(store.len(), 0);

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_backup_exclude_xattr_set_on_open() {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        let base = temp_dir("macos-xattr");
        let root = base.join("part-1");
        let cfg = DiskPrefixConfig::for_partition(
            root.clone(),
            [0x44; 32],
            [0x55; 32],
            64 << 20,
            MIN_PREFIX_HIT,
        )
        .with_base_dir(base.clone());
        let _store = DiskPrefixStore::open(cfg).unwrap();

        for dir in [&base, &root] {
            let c_path = CString::new(dir.as_os_str().as_bytes()).unwrap();
            let mut buf = [0u8; 128];
            let len = unsafe {
                libc::getxattr(
                    c_path.as_ptr(),
                    MACOS_BACKUP_EXCLUDE_XATTR.as_ptr().cast(),
                    buf.as_mut_ptr().cast(),
                    buf.len(),
                    0,
                    0,
                )
            };
            assert_eq!(
                len as usize,
                MACOS_BACKUP_EXCLUDE_PLIST.len(),
                "expected Time Machine exclusion plist on {}",
                dir.display()
            );
            assert_eq!(&buf[..len as usize], MACOS_BACKUP_EXCLUDE_PLIST);
        }

        let _ = fs::remove_dir_all(&base);
    }
}
