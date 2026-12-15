//! Persistent preparation markers and model and machine measurements.
//! The compiler owns executable selection
//! and its binary cache. A completed warm-up never establishes numerical
//! qualification or a performance measurement.

use seismic::measure::JsonFileStore;
use seismic::{DirectoryStore, Eviction};
use seismic_io::Durability;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

/// Bytes the cache keeps by default.
pub const DEFAULT_KERNEL_CACHE_BYTES: u64 = seismic::DEFAULT_STORE_CAPACITY;

const PREPARED: &str = "prepared";
const RECORDS: &str = "records";
const MEASUREMENT_ATTEMPTS: &str = "measurement-attempts";
const MEASUREMENT_REQUESTS: &str = "measurement-requests";
const MACHINE_FIGURES: &str = "machine-figures";
/// The directories under the root that hold no entry: eviction removes
/// nothing of them but abandoned temporary files.
const KEPT: [&str; 4] = [
    RECORDS,
    MEASUREMENT_ATTEMPTS,
    MEASUREMENT_REQUESTS,
    MACHINE_FIGURES,
];
/// Where a cache of an earlier build kept the programs Seismic formed and
/// the probe answers, which opening carries and removes ([`KernelCache::open`]).
const FORMER_ARTIFACTS: &str = "artifacts";

/// Measurement records and pending probe transfers survive cache eviction.
fn placement(path: &Path) -> Eviction {
    let directory = path
        .iter()
        .next()
        .and_then(|directory| directory.to_str())
        .unwrap_or_default();
    match directory {
        _ if KEPT.contains(&directory) => Eviction::Kept,
        FORMER_ARTIFACTS
            if path.iter().nth(1).and_then(|namespace| namespace.to_str())
                == Some(seismic::PROBE_NAMESPACE) =>
        {
            Eviction::Kept
        }
        _ => Eviction::Alone,
    }
}

#[derive(Debug)]
pub enum KernelCacheError {
    /// The cache directory could not be created.
    Create {
        path: PathBuf,
        error: std::io::Error,
    },
}

impl std::fmt::Display for KernelCacheError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Create { path, error } => {
                write!(f, "cannot create kernel cache {}: {error}", path.display())
            }
        }
    }
}

impl std::error::Error for KernelCacheError {}

/// Content address of the model preparation request.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PreparationKey(String);

impl PreparationKey {
    /// The key of `material`, a canonical rendering of everything the result
    /// depends on.
    pub fn of(material: &str) -> Self {
        let digest = Sha256::digest(material.as_bytes());
        Self(digest.iter().map(|byte| format!("{byte:02x}")).collect())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Remove `former`, the programs a cache of an earlier build kept, on a
/// thread of its own, off the path that opened the cache. A process that
/// ends first leaves the rest for its next opening; a process removing it
/// at once with another finds what the other removed gone.
fn remove_former_artifacts(former: PathBuf) {
    let removing = move || {
        match std::fs::remove_dir_all(&former) {
            Ok(()) => tracing::info!(
                "kernel cache: removed {}, the programs an earlier build kept there; every program forms through the user's program store",
                former.display()
            ),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => tracing::warn!("kernel cache: cannot remove {}: {error}; its next opening removes it", former.display()),
        }
    };
    if let Err(error) = seismic::threads::spawn("magnitude-cache-migrate", removing) {
        tracing::warn!("kernel cache: the removal of what an earlier build kept does not start: {error}; its next opening removes it");
    }
}

/// A kernel cache directory.
#[derive(Debug)]
pub struct KernelCache {
    store: DirectoryStore,
}

impl KernelCache {
    /// Open the cache at `root`, creating it, keeping `capacity` bytes of
    /// entries: the store begins evicting the least recently used beyond
    /// them. What a cache of an earlier build kept of programs is removed,
    /// its probe answers carried first into the user's store, before any
    /// device opens with them.
    pub fn open(root: PathBuf, capacity: u64) -> Result<Self, KernelCacheError> {
        let former = root.join(FORMER_ARTIFACTS);
        // Its probe answers are carried, synced, before any device opens
        // with them; it is removed only once every one is on disk in the
        // user's store, which the key the job stored each under still reads
        // (the executor's identity, the probe revision and layout).
        let removable = former.is_dir()
            && match seismic::carry_probe_results(&former.join(seismic::PROBE_NAMESPACE)) {
                Ok(carried) => {
                    if carried > 0 {
                        tracing::info!("kernel cache: carried {carried} probe answers an earlier build kept in {} into the user's program store", former.display());
                    }
                    true
                }
                Err(reason) => {
                    tracing::warn!("kernel cache: the probe answers an earlier build kept in {} are not carried ({reason}); it is kept for a later opening", former.display());
                    false
                }
            };
        let store = DirectoryStore::open(root.clone(), capacity, |path, _| placement(path))
            .map_err(|error| KernelCacheError::Create { path: root, error })?;
        if removable {
            remove_former_artifacts(former);
        }
        Ok(Self { store })
    }

    pub fn root(&self) -> &Path {
        self.store.root()
    }

    /// The measurement job's attempt records kept in the kernel cache at
    /// `root`, beside the measurement records they are of. Eviction leaves
    /// them alone.
    pub fn measurement_attempts(root: &Path) -> JsonFileStore {
        JsonFileStore::new(&root.join(MEASUREMENT_ATTEMPTS))
    }

    /// Seismic's measurement records kept in the kernel cache at `root`, one
    /// file per point key: the store a measurement reads and writes them
    /// through. Eviction leaves them alone: measured records stay valid while
    /// their key matches, while `Record::Unobtainable` entries are scoped to
    /// [`crate::executor_build`] so upgrades automatically re-attempt
    /// previously-unobtainable points.
    pub fn measurement_records(root: &Path) -> JsonFileStore {
        JsonFileStore::scoped_unobtainable(&root.join(RECORDS), crate::executor_build())
    }

    /// The point requests kept in the kernel cache at `root`
    /// (`assessment::PointRequests`): what the measurement job measures
    /// next, beside the records it stores. Eviction leaves them alone.
    pub fn measurement_requests(root: &Path) -> JsonFileStore {
        JsonFileStore::new(&root.join(MEASUREMENT_REQUESTS))
    }

    /// The machine's own generic figures kept in the kernel cache at `root`,
    /// measured once per machine and keyed by its identity (the host's
    /// page-release rate, `platform::ReleaseRate::of_machine`; a volume's
    /// write rate, `platform::VolumeReserve::of_volume`). Eviction leaves
    /// them alone.
    pub fn machine_figures(root: &Path) -> JsonFileStore {
        JsonFileStore::new(&root.join(MACHINE_FIGURES))
    }

    fn prepared_path(key: &PreparationKey) -> PathBuf {
        Path::new(PREPARED).join(format!("{}.json", key.as_str()))
    }

    /// What failed `doing` in the cache: an error of the access, never a
    /// miss.
    fn failed(&self, doing: &str, error: impl std::fmt::Display) -> String {
        format!("kernel cache {}: {doing}: {error}", self.root().display())
    }

    /// Whether preparation completed for this load. The marker is only a
    /// scheduling hint. The compiler checks executable identities on load.
    pub fn prepared(&self, key: &PreparationKey) -> Result<bool, String> {
        let path = Self::prepared_path(key);
        let records = self
            .store
            .reading()
            .map_err(|error| self.failed("cannot take its lock to read a record", error))?;
        records
            .read(&path, u64::MAX)
            .map(|record| record.as_deref() == Some(b"{}".as_slice()))
            .map_err(|error| self.failed(&format!("cannot read {}", path.display()), error))
    }

    /// Record that a Prepare of the load `key` names ran to its end.
    pub fn store_prepared(&self, key: &PreparationKey) -> Result<(), String> {
        let path = Self::prepared_path(key);
        let records = self
            .store
            .writing()
            .map_err(|error| self.failed("cannot take its lock to store a record", error))?;
        records
            .write(&path, b"{}", Durability::Durable)
            .map_err(|error| self.failed(&format!("cannot write {}", path.display()), error))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn scratch(name: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!(
            "magnitude-kernel-cache-{name}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        root
    }

    #[test]
    fn only_a_complete_preparation_marker_is_a_hit() {
        let root = scratch("prepared");
        let cache = KernelCache::open(root.clone(), DEFAULT_KERNEL_CACHE_BYTES).unwrap();
        let key = PreparationKey::of("material");
        assert!(!cache.prepared(&key).unwrap());
        fs::create_dir_all(root.join(PREPARED)).unwrap();
        fs::write(root.join(KernelCache::prepared_path(&key)), b"{").unwrap();
        assert!(!cache.prepared(&key).unwrap());
        cache.store_prepared(&key).unwrap();
        assert!(cache.prepared(&key).unwrap());
        assert!(!cache.prepared(&PreparationKey::of("different")).unwrap());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn eviction_preserves_measurements_and_probe_transfers() {
        let key = PreparationKey::of("material");
        assert_eq!(
            placement(&KernelCache::prepared_path(&key)),
            Eviction::Alone
        );
        let former_probes = Path::new(FORMER_ARTIFACTS).join(seismic::PROBE_NAMESPACE);
        for directory in KEPT.iter().map(Path::new).chain([former_probes.as_path()]) {
            assert_eq!(placement(directory), Eviction::Kept);
            assert_eq!(placement(&directory.join("digest.json")), Eviction::Kept);
        }
        // An earlier build's programs are entries, evicted whether or not
        // its probe answers have been carried.
        assert_eq!(placement(Path::new(FORMER_ARTIFACTS)), Eviction::Alone);
        assert_eq!(
            placement(&Path::new(FORMER_ARTIFACTS).join("metal").join("digest")),
            Eviction::Alone
        );
    }
}
