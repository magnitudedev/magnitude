//! Filesystem watches over the model locations, so models appear and disappear without a restart.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path, PathBuf, Prefix};
use std::time::Duration;

use magnitude_service_contracts::models::{
    DrafterChoice, DrafterReference, LocalModelsConfiguration,
};
use notify::{EventKind, RecursiveMode, Watcher};

use crate::identity::stable_path;
use crate::local_roots::is_partial_download;

const CASE_INSENSITIVE_OS: bool = cfg!(any(target_os = "macos", windows));

/// How long a location must be quiet before a change is reconciled.
pub(crate) const WATCH_DEBOUNCE: Duration = Duration::from_millis(1_500);

/// How often every enabled location is checked for becoming readable (after a permission change,
/// say), so it is scanned as soon as it is, without a restart.
pub(crate) const ROOT_RECHECK: Duration = Duration::from_secs(10);

/// How often a location whose watch could not start is rescanned instead.
pub(crate) const UNWATCHED_RESCAN: Duration = Duration::from_secs(60);

/// One watch. `interest` is the configured path it stands for; events under an ancestor watched
/// in place of a missing root count only on the way to that root.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct WatchTarget {
    pub(crate) path: PathBuf,
    pub(crate) recursive: bool,
    pub(crate) interest: PathBuf,
}

/// Every enabled root, recursively (a root that is one file through its folder, which also holds
/// its other shards and its drafters), and the directories of drafters attached by local path. A
/// root that does not exist yet is watched through its nearest existing ancestor, so creating it
/// is noticed.
pub(crate) fn watch_targets(configuration: &LocalModelsConfiguration) -> Vec<WatchTarget> {
    let roots = configuration
        .roots
        .iter()
        .filter(|root| root.enabled)
        .map(|root| existing_target(&root.path, true));
    let files = configuration
        .drafters
        .iter()
        .filter_map(|attachment| match &attachment.drafter {
            DrafterChoice::Reference {
                reference: DrafterReference::Local { path },
            } => path.parent(),
            _ => None,
        })
        .map(|directory| existing_target(directory, false));
    let mut targets = roots.chain(files).flatten().collect::<Vec<_>>();
    targets.sort();
    targets.dedup();
    targets
}

fn existing_target(path: &Path, recursive: bool) -> Option<WatchTarget> {
    let interest = stable_path(path);
    if path.is_dir() {
        return Some(WatchTarget {
            path: path.to_path_buf(),
            recursive,
            interest,
        });
    }
    path.ancestors()
        .skip(1)
        .find(|ancestor| ancestor.is_dir())
        .map(|ancestor| WatchTarget {
            path: ancestor.to_path_buf(),
            recursive: false,
            interest,
        })
}

/// Pure in-memory normalized path components for prefix matching without filesystem syscalls.
/// Strips Windows verbatim prefixes (`\\?\`) so canonicalized roots match OS watcher paths, and
/// optionally folds case on case-insensitive filesystems (macOS/Windows).
#[derive(Debug, Clone, PartialEq, Eq)]
struct NormalizedPath {
    components: Vec<String>,
}

impl NormalizedPath {
    fn from_path(path: &Path, case_insensitive: bool) -> Self {
        let mut components = Vec::new();
        let mut root_len = 0_usize;
        for component in path.components() {
            match component {
                Component::Prefix(prefix) => {
                    let normalized = normalize_prefix(prefix);
                    components.push(if case_insensitive {
                        normalized.to_lowercase()
                    } else {
                        normalized
                    });
                    root_len = components.len();
                }
                Component::RootDir => {
                    components.push(String::from("/"));
                    root_len = components.len();
                }
                Component::CurDir => {}
                Component::ParentDir => {
                    if components.len() > root_len
                        && components.last().is_some_and(|last| last != "..")
                    {
                        components.pop();
                    } else if root_len == 0 {
                        components.push(String::from(".."));
                    }
                }
                Component::Normal(part) => {
                    let text = part.to_string_lossy();
                    components.push(if case_insensitive {
                        text.to_lowercase()
                    } else {
                        text.into_owned()
                    });
                }
            }
        }
        Self { components }
    }

    /// Whether `self` is an ancestor of, equal to, or descendant of `other`.
    fn overlaps(&self, other: &Self) -> bool {
        !self.components.is_empty()
            && !other.components.is_empty()
            && self
                .components
                .iter()
                .zip(other.components.iter())
                .all(|(left, right)| left == right)
    }
}

fn normalize_prefix(prefix: std::path::PrefixComponent<'_>) -> String {
    match prefix.kind() {
        Prefix::VerbatimDisk(drive) | Prefix::Disk(drive) => {
            format!("{}:", char::from(drive))
        }
        Prefix::VerbatimUNC(server, share) | Prefix::UNC(server, share) => {
            format!(
                "\\\\{}\\{}",
                server.to_string_lossy(),
                share.to_string_lossy()
            )
        }
        Prefix::Verbatim(rest) => rest.to_string_lossy().into_owned(),
        Prefix::DeviceNS(device) => format!("\\\\.\\{}", device.to_string_lossy()),
    }
}

/// Pre-canonicalized watch rule built once when starting a watcher so the OS callback performs
/// pure in-memory prefix matching with zero filesystem syscalls.
#[derive(Debug, Clone)]
struct WatchScope {
    watch_path: PathBuf,
    scope: NormalizedPath,
    interest: PathBuf,
}

impl WatchScope {
    fn from_target(target: &WatchTarget, case_insensitive: bool) -> Self {
        let watch_path = stable_path(&target.path);
        let canonical_interest = stable_path(&target.interest);
        // For a single-file root (non-directory target), widen the match scope to its watched
        // parent directory so sibling shards and sibling drafters are never dropped, while still
        // reporting the configured root's `interest` for `ScanScope::Roots`.
        let scope_path = if std::fs::metadata(&canonical_interest)
            .is_ok_and(|metadata| !metadata.is_dir())
        {
            watch_path.clone()
        } else {
            canonical_interest
        };
        Self {
            watch_path,
            scope: NormalizedPath::from_path(&scope_path, case_insensitive),
            interest: target.interest.clone(),
        }
    }
}

/// The configured paths a change concerns: the locations it happened in, or a missing location
/// it may have created. Pure in-memory matching (no `canonicalize()` / filesystem syscalls).
fn affected(
    event: &notify::Event,
    scopes: &[WatchScope],
    case_insensitive: bool,
) -> BTreeSet<PathBuf> {
    if matches!(event.kind, EventKind::Access(_)) {
        return BTreeSet::new();
    }
    event
        .paths
        .iter()
        .filter(|path| !is_partial_download(path))
        .flat_map(|path| {
            let normalized = NormalizedPath::from_path(path, case_insensitive);
            scopes
                .iter()
                .filter(move |scope| normalized.overlaps(&scope.scope))
                .map(|scope| scope.interest.clone())
        })
        .collect()
}

/// Platform watcher backend.
///
/// On Windows, `notify 8.2`'s `ReadDirectoryChangesW` backend passes a stack
/// temporary as `lpBytesReturned` for async calls and closes directory handles
/// before draining pending APCs during teardown (`rewatch()`), which can cause
/// stack corruption / access violations under concurrent startup activity.
/// Model directories hold a small set of weight files and already debounce at
/// `WATCH_DEBOUNCE` (1.5 s), so a safe pure-Rust `PollWatcher` on Windows
/// eliminates the entire class of Win32 APC/handle-recycling hazards.
#[cfg(windows)]
type PlatformWatcher = notify::PollWatcher;
#[cfg(not(windows))]
type PlatformWatcher = notify::RecommendedWatcher;

#[cfg(any(windows, test))]
const WINDOWS_POLL_INTERVAL: Duration = Duration::from_secs(2);

/// `PollWatcher` configuration for Windows.
///
/// Disables symlink/junction traversal (`follow_symlinks(false)`): missing roots watch their
/// nearest existing ancestor non-recursively (e.g. `%LOCALAPPDATA%` when `%LOCALAPPDATA%\llama.cpp`
/// does not exist yet), and `notify::Config::default()` sets `follow_symlinks: true`, causing
/// `walkdir` to follow Windows' built-in self-referential junctions (such as
/// `AppData\Local\Application Data -> AppData\Local`) and log a `Loop` warning on every poll.
/// Configured root paths are already canonicalized by `WatchScope::from_target`, and symlink
/// entries inside watched directories (such as Hugging Face cache snapshots) are still observed
/// via their own link metadata without following directory cycles.
#[cfg(any(windows, test))]
fn windows_poll_config() -> notify::Config {
    notify::Config::default()
        .with_poll_interval(WINDOWS_POLL_INTERVAL)
        .with_follow_symlinks(false)
}

/// A set of watches that calls `on_change` with the configured paths a burst of events concerned,
/// once the burst has settled. Dropping it stops watching and reports a burst still settling.
pub(crate) struct RootWatcher {
    targets: Vec<WatchTarget>,
    unwatched: BTreeSet<PathBuf>,
    watch_errors: BTreeMap<PathBuf, String>,
    _watcher: PlatformWatcher,
}

/// Whether a path is a filesystem root, which names a whole volume: `/` on Unix, or `C:\` on
/// Windows. Such a path has no parent to watch it through and no subtree to bound it.
fn is_filesystem_root(path: &Path) -> bool {
    path.parent().is_none()
}

/// The reason a filesystem root is not watched, as `watch_errors` records it.
const FILESYSTEM_ROOT_REASON: &str = "a filesystem root is rescanned periodically instead of watched";

/// Whether a watch failure on `path` with `error` should emit a warning given the previous
/// watcher's recorded errors: warns once when a path enters an error state (or its error changes),
/// stays silent while the error is unchanged, and re-arms once the path becomes watchable again.
fn should_warn_watch_error(
    prior_errors: &BTreeMap<PathBuf, String>,
    path: &Path,
    error: &str,
) -> bool {
    prior_errors.get(path).map(String::as_str) != Some(error)
}

impl RootWatcher {
    pub(crate) fn start(
        targets: Vec<WatchTarget>,
        prior_errors: &BTreeMap<PathBuf, String>,
        on_change: impl Fn(BTreeSet<PathBuf>) + Send + 'static,
    ) -> Option<Self> {
        let runtime = tokio::runtime::Handle::try_current().ok()?;
        let (events, received) = tokio::sync::mpsc::unbounded_channel::<BTreeSet<PathBuf>>();
        let scopes = targets
            .iter()
            .map(|target| WatchScope::from_target(target, CASE_INSENSITIVE_OS))
            .collect::<Vec<_>>();
        let watch_paths = scopes
            .iter()
            .map(|scope| scope.watch_path.clone())
            .collect::<Vec<_>>();
        let event_handler = move |event: notify::Result<notify::Event>| {
            if let Ok(event) = event {
                let affected = affected(&event, &scopes, CASE_INSENSITIVE_OS);
                if !affected.is_empty() {
                    let _ = events.send(affected);
                }
            }
        };
        #[cfg(windows)]
        let watcher_result = notify::PollWatcher::new(event_handler, windows_poll_config());
        #[cfg(not(windows))]
        let watcher_result = notify::recommended_watcher(event_handler);
        let mut watcher = watcher_result
            .inspect_err(|error| tracing::warn!(%error, "model location watcher could not start"))
            .ok()?;
        let mut unwatched = BTreeSet::new();
        let mut watch_errors = BTreeMap::new();
        for (target, watch_path) in targets.iter().zip(&watch_paths) {
            // A location that names a whole volume is not watched: a recursive poll of it costs the
            // machine a full walk of the volume every poll interval, and finds only what a periodic
            // rescan finds anyway. It is rescanned like a location whose watch could not start.
            if is_filesystem_root(watch_path) {
                if should_warn_watch_error(prior_errors, watch_path, FILESYSTEM_ROOT_REASON) {
                    tracing::warn!(
                        path = %watch_path.display(),
                        "model location is a filesystem root; it is rescanned periodically instead of watched"
                    );
                }
                watch_errors.insert(watch_path.clone(), String::from(FILESYSTEM_ROOT_REASON));
                unwatched.insert(target.interest.clone());
                continue;
            }
            let mode = if target.recursive {
                RecursiveMode::Recursive
            } else {
                RecursiveMode::NonRecursive
            };
            #[cfg(windows)]
            let watch_result = std::fs::metadata(watch_path)
                .map_err(|error| notify::Error::io(error).add_path(watch_path.clone()))
                .and_then(|_| watcher.watch(watch_path, mode));
            #[cfg(not(windows))]
            let watch_result = watcher.watch(watch_path, mode);
            if let Err(error) = watch_result {
                let message = error.to_string();
                if should_warn_watch_error(prior_errors, watch_path, &message) {
                    tracing::warn!(
                        path = %watch_path.display(),
                        %error,
                        "model location is not watched; it is rescanned periodically instead"
                    );
                }
                watch_errors.insert(watch_path.clone(), message);
                unwatched.insert(target.interest.clone());
            }
        }
        runtime.spawn(debounced(received, on_change));
        Some(Self {
            targets,
            unwatched,
            watch_errors,
            _watcher: watcher,
        })
    }

    pub(crate) fn targets(&self) -> &[WatchTarget] {
        &self.targets
    }

    /// The configured paths whose watch could not start, which are rescanned periodically.
    pub(crate) fn unwatched(&self) -> &BTreeSet<PathBuf> {
        &self.unwatched
    }

    /// Watch errors recorded when this watcher started, keyed by watched path.
    pub(crate) fn watch_errors(&self) -> &BTreeMap<PathBuf, String> {
        &self.watch_errors
    }
}

/// Reports each burst of changes once `WATCH_DEBOUNCE` passes without more. A burst still
/// settling when the watch stops (replaced because a location was added, say, or dropped) is
/// reported then, never lost: the watcher owns the only sender, so stopping it ends the channel.
pub(crate) async fn debounced(
    mut received: tokio::sync::mpsc::UnboundedReceiver<BTreeSet<PathBuf>>,
    on_change: impl Fn(BTreeSet<PathBuf>),
) {
    while let Some(mut affected) = received.recv().await {
        loop {
            match tokio::time::timeout(WATCH_DEBOUNCE, received.recv()).await {
                Ok(Some(more)) => affected.extend(more),
                Ok(None) => {
                    on_change(affected);
                    return;
                }
                Err(_) => break,
            }
        }
        on_change(affected);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnitude_service_contracts::models::{ModelRoot, ModelRootKind};
    use notify::event::{CreateKind, ModifyKind};

    fn create_event(path: PathBuf) -> notify::Event {
        notify::Event {
            kind: EventKind::Create(CreateKind::File),
            paths: vec![path],
            attrs: Default::default(),
        }
    }

    #[test]
    fn a_filesystem_root_is_not_a_watchable_location() {
        assert!(is_filesystem_root(Path::new("/")));
        #[cfg(windows)]
        assert!(is_filesystem_root(Path::new("C:\\")));
        let temporary = tempfile::tempdir().unwrap();
        assert!(!is_filesystem_root(temporary.path()));
    }

    #[test]
    fn single_file_root_admits_sibling_shards_and_drafters() {
        let temporary = tempfile::tempdir().unwrap();
        let dir = temporary.path().join("models");
        std::fs::create_dir_all(&dir).unwrap();
        let shard1 = dir.join("model-00001-of-00002.gguf");
        std::fs::write(&shard1, b"shard1").unwrap();

        let configuration = LocalModelsConfiguration {
            roots: vec![ModelRoot {
                kind: ModelRootKind::Folder,
                path: shard1.clone(),
                enabled: true,
            }],
            ..LocalModelsConfiguration::default()
        };
        let targets = watch_targets(&configuration);
        assert_eq!(targets.len(), 1);
        let scopes = targets
            .iter()
            .map(|target| WatchScope::from_target(target, CASE_INSENSITIVE_OS))
            .collect::<Vec<_>>();
        let expected_interest = stable_path(&shard1);
        let canonical_dir = stable_path(&dir);

        let shard2_event = create_event(canonical_dir.join("model-00002-of-00002.gguf"));
        assert_eq!(
            affected(&shard2_event, &scopes, CASE_INSENSITIVE_OS),
            BTreeSet::from([expected_interest.clone()])
        );

        let drafter_event = create_event(canonical_dir.join("drafter.gguf"));
        assert_eq!(
            affected(&drafter_event, &scopes, CASE_INSENSITIVE_OS),
            BTreeSet::from([expected_interest.clone()])
        );

        let unrelated_event = create_event(stable_path(temporary.path()).join("other.gguf"));
        assert!(affected(&unrelated_event, &scopes, CASE_INSENSITIVE_OS).is_empty());

        let partial_event = create_event(canonical_dir.join("model-00002-of-00002.gguf.part"));
        assert!(affected(&partial_event, &scopes, CASE_INSENSITIVE_OS).is_empty());
    }

    #[test]
    fn case_insensitive_matching_admits_missing_root_created_with_different_casing() {
        let temporary = tempfile::tempdir().unwrap();
        let missing = temporary.path().join("MissingDir").join("Models");
        let configuration = LocalModelsConfiguration {
            roots: vec![ModelRoot {
                kind: ModelRootKind::Folder,
                path: missing.clone(),
                enabled: true,
            }],
            ..LocalModelsConfiguration::default()
        };
        let targets = watch_targets(&configuration);
        assert_eq!(targets.len(), 1);
        let expected_interest = stable_path(&missing);
        let canonical_base = stable_path(temporary.path());

        let insensitive_scopes = targets
            .iter()
            .map(|target| WatchScope::from_target(target, true))
            .collect::<Vec<_>>();
        let created_different_case = notify::Event {
            kind: EventKind::Modify(ModifyKind::Name(notify::event::RenameMode::Any)),
            paths: vec![canonical_base.join("missingdir")],
            attrs: Default::default(),
        };
        assert_eq!(
            affected(&created_different_case, &insensitive_scopes, true),
            BTreeSet::from([expected_interest.clone()])
        );

        let unrelated_sibling = create_event(canonical_base.join("unrelated"));
        assert!(affected(&unrelated_sibling, &insensitive_scopes, true).is_empty());

        let sensitive_scopes = targets
            .iter()
            .map(|target| WatchScope::from_target(target, false))
            .collect::<Vec<_>>();
        assert!(affected(&created_different_case, &sensitive_scopes, false).is_empty());
    }

    #[test]
    fn unchanged_watch_errors_warn_once_and_rearm_after_recovery() {
        let path = PathBuf::from("/usr/share/ollama");
        let denied = "Permission denied (os error 13)";
        let empty = BTreeMap::new();
        assert!(should_warn_watch_error(&empty, &path, denied));

        let prior = BTreeMap::from([(path.clone(), denied.to_owned())]);
        assert!(!should_warn_watch_error(&prior, &path, denied));
        assert!(should_warn_watch_error(&prior, &path, "Not a directory"));
        assert!(should_warn_watch_error(&empty, &path, denied));
    }

    #[test]
    fn windows_poll_config_disables_symlink_following_to_avoid_junction_loops() {
        let config = windows_poll_config();
        assert_eq!(config.poll_interval(), Some(WINDOWS_POLL_INTERVAL));
        assert!(!config.follow_symlinks());

        #[cfg(unix)]
        {
            let temporary = tempfile::tempdir().unwrap();
            let ancestor = temporary.path().join("Local");
            std::fs::create_dir_all(&ancestor).unwrap();
            // Mirror Windows' built-in `AppData\Local\Application Data -> AppData\Local` junction.
            std::os::unix::fs::symlink(&ancestor, ancestor.join("Application Data")).unwrap();

            for mode in [RecursiveMode::NonRecursive, RecursiveMode::Recursive] {
                let (sender, receiver) = std::sync::mpsc::channel();
                let mut watcher = notify::PollWatcher::new(
                    move |event| {
                        let _ = sender.send(event);
                    },
                    config.with_manual_polling(),
                )
                .unwrap();
                watcher.watch(&ancestor, mode).unwrap();
                watcher.poll().unwrap();

                let marker = ancestor.join(format!("llama.cpp-{mode:?}"));
                std::fs::create_dir(&marker).unwrap();
                watcher.poll().unwrap();

                let deadline = std::time::Instant::now() + Duration::from_secs(5);
                let mut observed_marker = false;
                while let Some(remaining) = deadline.checked_duration_since(std::time::Instant::now()) {
                    match receiver.recv_timeout(remaining) {
                        Ok(Ok(event)) => {
                            if event.paths.iter().any(|path| path == &marker) {
                                observed_marker = true;
                                break;
                            }
                        }
                        Ok(Err(error)) => {
                            panic!(
                                "poll watcher must not emit symlink loop errors in {mode:?} mode: {error:?}"
                            );
                        }
                        Err(_) => break,
                    }
                }
                drop(watcher);
                for event in receiver.try_iter() {
                    assert!(
                        event.is_ok(),
                        "poll watcher must not emit symlink loop errors in {mode:?} mode: {event:?}"
                    );
                }
                assert!(
                    observed_marker,
                    "poll watcher must still observe new child entries in {mode:?} mode"
                );
            }
        }
    }
}
