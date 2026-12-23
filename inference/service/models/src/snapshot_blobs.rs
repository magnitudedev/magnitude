//! Resolution of Hugging Face-layout snapshot entries to the repository blobs they publish.
//!
//! A snapshot entry is a symlink into `<repository>/blobs/` on Unix and a hard link to the blob on
//! Windows. The repository blob entry is named by the file's content hash, so it is what identifies
//! the content. Classic caches keep the bytes in that entry. Caches written by current
//! `huggingface_hub` make the entry itself a symlink into a store shared by every repository,
//! `<hub>/blobs/<xx>/<hash>`, whose name is not the file's Hub hash. Either way the bytes must stay
//! inside the hub root the repository lives in.
//!
//! A volume without links (exFAT, FAT32) cannot let an entry share its blob's bytes, and copying
//! them into every entry would store every download twice. There the verified blob is moved into
//! the entry instead, and its relocation record, `blobs/<name>.relocated`, names the entries that
//! hold its bytes, one per line, relative to the repository root ([`relocate`]). The record is a
//! file of the model store, published and read through it, and written before the blob moves, so
//! a crash between the two leaves the blob where it was. An entry a relocation record names
//! publishes that blob as a link to it would ([`RepositoryBlobs::resolve`], [`publishes`]).
//!
//! A snapshot is published whole: the blob moves into the snapshot's stage, which the record
//! names beside the entry it is published as, and the stage is renamed into place. A publisher
//! that fails takes the blob back out of its stage; one that dies leaves it there, and the next
//! takes it back ([`restore_staged`]) until the store's sweep removes the abandoned stage.
//!
//! Without links two entries cannot share bytes either: a download is stored once, but a second
//! snapshot that keeps the same content beside the first (another revision of the repository)
//! holds a copy of its own, copied from the first as a download copies a file of this computer:
//! admitted against the volume's space, cancellable and verified before it becomes the blob
//! again (`download::relocated_source`). Every entry so holds bytes of its own, which deleting it
//! frees, the record then naming it no more.

use std::cell::OnceCell;
use std::collections::{BTreeMap, HashMap};
use std::ffi::OsStr;
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};

use same_file::Handle;

const MAX_LINK_HOPS: usize = 16;

/// Where a repository blob entry keeps its bytes: in the entry itself, or in a store the hub
/// shares between repositories.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BlobStorage {
    Repository,
    Shared,
}

/// The repository blob entry a snapshot entry publishes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RepositoryBlob {
    /// The entry under the repository's blobs as resolved, a form only the resolver's own paths
    /// share; the store names the blob by [`Self::within_repository`].
    entry: PathBuf,
    pub(crate) storage: BlobStorage,
}

impl RepositoryBlob {
    /// The entry's name, which the Hub layout makes the file's content hash.
    pub(crate) fn name(&self) -> &OsStr {
        self.entry
            .file_name()
            .expect("invariant violated: a repository blob is an entry named in its blobs")
    }

    /// The entry's path within its repository, `blobs/<name>`, whatever links lead to the
    /// repository or the store holding it.
    pub(crate) fn within_repository(&self) -> PathBuf {
        Path::new("blobs").join(self.name())
    }
}

pub(crate) struct RepositoryBlobs {
    roots: Option<Roots>,
    by_identity: OnceCell<HashMap<Handle, RepositoryBlob>>,
    by_relocation: OnceCell<HashMap<PathBuf, RepositoryBlob>>,
}

/// The suffix of a blob's relocation record.
const RELOCATED: &str = ".relocated";

/// The relocation record of the blob at `blob`.
fn relocation_record(blob: &Path) -> PathBuf {
    let mut record = blob.as_os_str().to_owned();
    record.push(RELOCATED);
    PathBuf::from(record)
}

/// The most a relocation record holds: a line for each entry naming the blob.
const LARGEST_RECORD: u64 = 1 << 20;

/// The lines of the relocation record of the blob at `blob`, read as the store reads a file
/// without a lock (`store_fs::read_file`): none when it has none.
fn record_lines(blob: &Path) -> Vec<String> {
    crate::store_fs::read_file(&relocation_record(blob), LARGEST_RECORD)
        .ok()
        .flatten()
        .and_then(|bytes| String::from_utf8(bytes).ok())
        .map(|lines| lines.lines().filter(|line| !line.is_empty()).map(str::to_owned).collect())
        .unwrap_or_default()
}

/// The entries, under `repository_root`, the relocation record of the blob at `blob` names: none
/// when it has none.
pub(crate) fn relocated_entries(repository_root: &Path, blob: &Path) -> Vec<PathBuf> {
    record_lines(blob).iter().map(|line| repository_root.join(line)).collect()
}

/// Every relocation record of the repository at `repository_root`, by the blob it is of, with the
/// entries it names. A record found only as the version a replacement set aside of it counts.
pub(crate) fn relocation_records(repository_root: &Path) -> BTreeMap<PathBuf, Vec<PathBuf>> {
    let blobs = repository_root.join("blobs");
    let Ok(names) = fs::read_dir(&blobs) else {
        return BTreeMap::new();
    };
    names
        .filter_map(Result::ok)
        .filter_map(|name| {
            let name = seismic_io::published_name(&name.file_name())?;
            let blob = blobs.join(name.strip_suffix(RELOCATED)?);
            let entries = relocated_entries(repository_root, &blob);
            Some((blob, entries))
        })
        .collect()
}

/// Whether the entry at `entry` holds the bytes of the blob at `blob`, which were moved into it
/// on a volume without hard links.
pub(crate) fn publishes(repository_root: &Path, blob: &Path, entry: &Path) -> bool {
    let Ok(entry) = entry.canonicalize() else {
        return false;
    };
    relocated_entries(repository_root, blob)
        .iter()
        .any(|named| named.canonicalize().is_ok_and(|named| named == entry))
}

/// Whether `error` is a volume refusing the links snapshot entries are made of: hard links on
/// Windows, symlinks on Unix (exFAT and FAT32 support neither).
pub(crate) fn links_unsupported(error: &io::Error) -> bool {
    if error.kind() == io::ErrorKind::Unsupported {
        return true;
    }
    // ERROR_INVALID_FUNCTION, ERROR_NOT_SUPPORTED.
    #[cfg(windows)]
    let refused = matches!(error.raw_os_error(), Some(1 | 50));
    // EPERM: what Linux and macOS exFAT and FAT drivers answer a symlink with.
    #[cfg(not(windows))]
    let refused = error.raw_os_error() == Some(1);
    refused
}

/// Test builds only: end the process at `point`, as a crash or a power loss there would, when
/// the test running it in a child process names it.
#[cfg(test)]
pub(crate) fn crash_point(point: &str) {
    if std::env::var("MAGNITUDE_CRASH_AT").is_ok_and(|at| at == point) {
        std::process::abort();
    }
}

#[cfg(not(test))]
#[inline(always)]
pub(crate) fn crash_point(_: &str) {}

/// Test volumes without links: entries under a root registered here are refused as exFAT
/// refuses them, whatever volume the test runs on.
#[cfg(test)]
pub(crate) mod without_links {
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;

    static ROOTS: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());

    pub(crate) fn register(root: &Path) {
        ROOTS.lock().unwrap().push(root.to_owned());
    }

    pub(crate) fn covers(path: &Path) -> bool {
        ROOTS.lock().unwrap().iter().any(|root| path.starts_with(root))
    }
}

/// Move the verified blob at `blob` into the entry at `staged`, the entry its snapshot publishes
/// at `published` (the same path, or the one a staged snapshot is renamed onto), on a volume
/// without hard links: both are first named among the entries that hold the blob's bytes. Its
/// caller holds the repository's record.
pub(crate) fn relocate(repository_root: &Path, blob: &Path, staged: &Path, published: &Path) -> io::Result<()> {
    edit_record(repository_root, blob, &[published, staged], &[])?;
    crash_point("relocate:after_record");
    fs::rename(blob, staged)?;
    crash_point("relocate:after_move");
    Ok(())
}

/// The entry of a published snapshot, of `size` bytes, that holds the bytes of the blob at `blob`
/// on a volume without links, should one do.
pub(crate) fn relocated_holder(repository_root: &Path, blob: &Path, size: u64) -> Option<PathBuf> {
    record_lines(blob)
        .into_iter()
        .filter(|line| !staged_line(line))
        .map(|line| repository_root.join(line))
        .find(|entry| fs::metadata(entry).is_ok_and(|metadata| metadata.is_file() && metadata.len() == size))
}

/// Move the bytes of the blob at `blob`, `size` of them, back out of the stage of a snapshot whose
/// publisher died before renaming it into place ([`relocate`]): whether they were there. Its
/// caller holds the repository's record.
pub(crate) fn restore_staged(repository_root: &Path, blob: &Path, size: u64) -> io::Result<bool> {
    let Some(staged) = record_lines(blob).into_iter().filter(|line| staged_line(line)).map(|line| repository_root.join(line)).find(
        |entry| fs::metadata(entry).is_ok_and(|metadata| metadata.is_file() && metadata.len() == size),
    ) else {
        return Ok(false);
    };
    fs::rename(&staged, blob)?;
    edit_record(repository_root, blob, &[], &[&staged])?;
    Ok(true)
}

/// Whether a record's line names an entry of a stage: a folder under a temporary name of the
/// store's, never a snapshot's.
fn staged_line(line: &str) -> bool {
    line.split('/').any(|name| seismic_io::published_name(OsStr::new(name)).is_none())
}

/// Name the entries `adding` among those holding the bytes of the blob at `blob`, and neither
/// `removing` nor any other entry that is gone: the record published through the store
/// (`store_fs::publish_file`), or removed through it once it names none. Its caller holds the
/// repository's record.
pub(crate) fn edit_record(repository_root: &Path, blob: &Path, adding: &[&Path], removing: &[&Path]) -> io::Result<()> {
    let line = |entry: &&Path| record_line(repository_root, entry);
    let adding = adding.iter().map(line).collect::<io::Result<Vec<_>>>()?;
    let removing = removing.iter().map(line).collect::<io::Result<Vec<_>>>()?;
    let before = record_lines(blob);
    let mut lines = before
        .iter()
        .filter(|kept| {
            !removing.contains(kept)
                && (adding.contains(kept) || repository_root.join(kept.as_str()).symlink_metadata().is_ok())
        })
        .cloned()
        .collect::<Vec<_>>();
    for added in adding {
        if !lines.contains(&added) {
            lines.push(added);
        }
    }
    if lines == before {
        return Ok(());
    }
    let record = relocation_record(blob);
    if lines.is_empty() {
        return seismic_io::remove_published(&record);
    }
    let mut bytes = lines.join("\n");
    bytes.push('\n');
    crate::store_fs::publish_file(&record, bytes.as_bytes())
}

/// The line naming the entry at `entry`, under `repository_root`, in a relocation record.
fn record_line(repository_root: &Path, entry: &Path) -> io::Result<String> {
    let relative = entry.strip_prefix(repository_root).map_err(|_| {
        io::Error::other(format!("a snapshot entry lies outside its repository: {}", entry.display()))
    })?;
    Ok(relative
        .components()
        .map(|component| component.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/"))
}

struct Roots {
    blobs: PathBuf,
    hub: PathBuf,
}

impl RepositoryBlobs {
    /// Observes `<repository_root>/blobs`, whose bytes may live anywhere under the hub root that
    /// contains the repository. A repository without blobs resolves nothing.
    pub(crate) fn open(repository_root: &Path) -> io::Result<Self> {
        let blobs = match repository_root.join("blobs").canonicalize() {
            Ok(blobs) => blobs,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                return Ok(Self {
                    roots: None,
                    by_identity: OnceCell::new(),
                    by_relocation: OnceCell::new(),
                });
            }
            Err(error) => return Err(error),
        };
        let hub = repository_root
            .canonicalize()?
            .parent()
            .map(Path::to_path_buf)
            .ok_or_else(|| io::Error::other("Hugging Face repository has no hub root"))?;
        Ok(Self {
            roots: Some(Roots { blobs, hub }),
            by_identity: OnceCell::new(),
            by_relocation: OnceCell::new(),
        })
    }

    /// The repository blob a snapshot entry publishes, or `None` when the entry is not a link to
    /// one of this repository's blobs whose bytes stay inside the hub.
    pub(crate) fn resolve(&self, entry: &Path) -> io::Result<Option<RepositoryBlob>> {
        let Some(roots) = &self.roots else {
            return Ok(None);
        };
        let kind = fs::symlink_metadata(entry)?.file_type();
        if kind.is_symlink() {
            return roots.follow(entry);
        }
        if !kind.is_file() {
            return Ok(None);
        }
        let identity = Handle::from_path(entry)?;
        if let Some(blob) = self.identities(roots).get(&identity) {
            return Ok(Some(blob.clone()));
        }
        Ok(self.relocations(roots).get(&entry.canonicalize()?).cloned())
    }

    /// Every entry a relocation record of this repository names, canonical, with the blob whose
    /// bytes it holds.
    fn relocations(&self, roots: &Roots) -> &HashMap<PathBuf, RepositoryBlob> {
        self.by_relocation.get_or_init(|| {
            let Some(repository_root) = roots.blobs.parent() else {
                return HashMap::new();
            };
            let mut relocated = HashMap::new();
            for (blob, entries) in relocation_records(repository_root) {
                for entry in entries {
                    if let Ok(entry) = entry.canonicalize()
                        && entry.starts_with(&roots.hub)
                        && entry.is_file()
                    {
                        relocated.insert(
                            entry,
                            RepositoryBlob {
                                entry: blob.clone(),
                                storage: BlobStorage::Repository,
                            },
                        );
                    }
                }
            }
            relocated
        })
    }

    fn identities(&self, roots: &Roots) -> &HashMap<Handle, RepositoryBlob> {
        self.by_identity.get_or_init(|| {
            let Ok(entries) = fs::read_dir(&roots.blobs) else {
                return HashMap::new();
            };
            entries
                .filter_map(Result::ok)
                .filter_map(|entry| roots.blob_at(&entry.file_name()).ok().flatten())
                .filter_map(|blob| {
                    Handle::from_path(&blob.entry)
                        .ok()
                        .map(|identity| (identity, blob))
                })
                .collect()
        })
    }
}

impl Roots {
    /// Follows a snapshot entry's link chain one hop at a time until it reaches an entry directly
    /// under the repository's blobs.
    fn follow(&self, entry: &Path) -> io::Result<Option<RepositoryBlob>> {
        let mut current = entry.to_path_buf();
        for _ in 0..MAX_LINK_HOPS {
            let (Some(parent), Some(name)) = (current.parent(), current.file_name()) else {
                return Ok(None);
            };
            let parent = parent.canonicalize()?;
            if parent == self.blobs {
                return self.blob_at(name);
            }
            let located = parent.join(name);
            if !fs::symlink_metadata(&located)?.file_type().is_symlink() {
                return Ok(None);
            }
            current = link_destination(&parent, &fs::read_link(&located)?);
        }
        Ok(None)
    }

    /// The blob at the entry `name` of the repository's blobs, when its bytes are a regular file
    /// inside the hub.
    fn blob_at(&self, name: &OsStr) -> io::Result<Option<RepositoryBlob>> {
        let entry = self.blobs.join(name);
        let target = entry.canonicalize()?;
        if !target.starts_with(&self.hub) || !target.is_file() {
            return Ok(None);
        }
        let storage = if target == entry {
            BlobStorage::Repository
        } else {
            BlobStorage::Shared
        };
        Ok(Some(RepositoryBlob { entry, storage }))
    }
}

/// Where a link in the canonical directory `parent` points. A relative target's `..` steps are
/// applied to `parent` lexically, which is exact because a canonical path holds no links: Windows
/// canonical paths are verbatim (`\\?\C:\…`), and the OS does not resolve `..` inside those, so
/// joining `..\..\blobs\<hash>` onto one would name nothing.
fn link_destination(parent: &Path, target: &Path) -> PathBuf {
    if target.has_root() {
        return target.to_path_buf();
    }
    let mut destination = parent.to_path_buf();
    for component in target.components() {
        match component {
            Component::ParentDir => {
                destination.pop();
            }
            Component::CurDir => {}
            Component::Normal(name) => destination.push(name),
            Component::RootDir | Component::Prefix(_) => return target.to_path_buf(),
        }
    }
    destination
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_symlinked_and_hard_linked_entries_to_their_blob() {
        let temporary = tempfile::tempdir().expect("temporary root");
        let repository = temporary.path().join("models--owner--model");
        let blobs = repository.join("blobs");
        let snapshot = repository.join("snapshots/commit");
        fs::create_dir_all(&blobs).expect("blobs");
        fs::create_dir_all(&snapshot).expect("snapshot");
        fs::write(blobs.join("first"), b"first").expect("first blob");
        fs::write(blobs.join("second"), b"second").expect("second blob");
        fs::hard_link(blobs.join("first"), snapshot.join("hard.gguf")).expect("hard link");
        fs::write(snapshot.join("copy.gguf"), b"first").expect("unlinked copy");
        #[cfg(unix)]
        std::os::unix::fs::symlink("../../blobs/second", snapshot.join("soft.gguf"))
            .expect("symlink");

        let resolver = RepositoryBlobs::open(&repository).expect("repository blobs");
        let canonical = blobs.canonicalize().expect("canonical blobs");
        let owned = |name: &str| RepositoryBlob {
            entry: canonical.join(name),
            storage: BlobStorage::Repository,
        };
        assert_eq!(
            resolver
                .resolve(&snapshot.join("hard.gguf"))
                .expect("hard link"),
            Some(owned("first"))
        );
        assert_eq!(
            resolver.resolve(&snapshot.join("copy.gguf")).expect("copy"),
            None
        );
        #[cfg(unix)]
        assert_eq!(
            resolver
                .resolve(&snapshot.join("soft.gguf"))
                .expect("symlink"),
            Some(owned("second"))
        );
        assert!(resolver.resolve(&snapshot.join("missing.gguf")).is_err());
    }

    /// A volume without hard links stores the bytes once, in the entry: the entry still resolves
    /// to its blob, while an unrelated copy of the same bytes does not.
    #[test]
    fn a_relocated_blob_is_published_by_the_entry_holding_its_bytes() {
        let temporary = tempfile::tempdir().expect("temporary root");
        let repository = temporary.path().join("models--owner--model");
        let blobs = repository.join("blobs");
        let snapshot = repository.join("snapshots/commit");
        fs::create_dir_all(&blobs).expect("blobs");
        fs::create_dir_all(&snapshot).expect("snapshot");
        let blob = blobs.join("a".repeat(64));
        fs::write(&blob, b"weights").expect("verified blob");
        let entry = snapshot.join("model.gguf");

        relocate(&repository, &blob, &entry, &entry).expect("relocation");
        fs::write(snapshot.join("copy.gguf"), b"weights").expect("unrelated copy");

        assert!(!blob.exists(), "the bytes are stored once");
        assert_eq!(fs::read(&entry).expect("entry"), b"weights");
        assert!(publishes(&repository, &blob, &entry));
        assert!(!publishes(&repository, &blob, &snapshot.join("copy.gguf")));
        let resolver = RepositoryBlobs::open(&repository).expect("repository blobs");
        let resolved = resolver.resolve(&entry).expect("entry").expect("relocated blob");
        assert_eq!((resolved.name(), resolved.storage), (blob.file_name().unwrap(), BlobStorage::Repository));
        assert_eq!(resolver.resolve(&snapshot.join("copy.gguf")).expect("copy"), None);
    }

    #[cfg(unix)]
    #[test]
    fn resolves_entries_whose_blob_links_into_the_shared_hub_store() {
        use std::os::unix::fs::symlink;

        let temporary = tempfile::tempdir().expect("temporary root");
        let hub = temporary.path().join("hub");
        let repository = hub.join("models--owner--model");
        let blobs = repository.join("blobs");
        let snapshot = repository.join("snapshots/commit");
        let shared = hub.join("blobs/de");
        fs::create_dir_all(&blobs).expect("blobs");
        fs::create_dir_all(&snapshot).expect("snapshot");
        fs::create_dir_all(&shared).expect("shared store");
        let hub_hash = "a".repeat(64);
        let store_hash = format!("de{}", "b".repeat(62));
        fs::write(shared.join(&store_hash), b"weights").expect("shared blob");
        symlink(
            format!("../../blobs/de/{store_hash}"),
            blobs.join(&hub_hash),
        )
        .expect("repository blob link");
        symlink(
            format!("../../blobs/{hub_hash}"),
            snapshot.join("model.gguf"),
        )
        .expect("snapshot link");

        let resolver = RepositoryBlobs::open(&repository).expect("repository blobs");
        let resolved = resolver
            .resolve(&snapshot.join("model.gguf"))
            .expect("shared entry")
            .expect("resolves");
        assert_eq!(
            resolved,
            RepositoryBlob {
                entry: blobs
                    .canonicalize()
                    .expect("canonical blobs")
                    .join(&hub_hash),
                storage: BlobStorage::Shared,
            }
        );
        assert_eq!(resolved.name(), hub_hash.as_str());
        assert_eq!(resolved.within_repository(), Path::new("blobs").join(&hub_hash));
    }

    #[cfg(unix)]
    #[test]
    fn rejects_blob_links_that_leave_the_hub() {
        use std::os::unix::fs::symlink;

        let temporary = tempfile::tempdir().expect("temporary root");
        let hub = temporary.path().join("hub");
        let repository = hub.join("models--owner--model");
        let blobs = repository.join("blobs");
        let snapshot = repository.join("snapshots/commit");
        fs::create_dir_all(&blobs).expect("blobs");
        fs::create_dir_all(&snapshot).expect("snapshot");
        fs::write(temporary.path().join("outside"), b"weights").expect("outside file");
        symlink(temporary.path().join("outside"), blobs.join("hash")).expect("escaping blob");
        symlink("../../blobs/hash", snapshot.join("model.gguf")).expect("snapshot link");
        symlink(
            temporary.path().join("outside"),
            snapshot.join("direct.gguf"),
        )
        .expect("direct link");

        let resolver = RepositoryBlobs::open(&repository).expect("repository blobs");
        assert_eq!(
            resolver
                .resolve(&snapshot.join("model.gguf"))
                .expect("escaping entry"),
            None
        );
        assert_eq!(
            resolver
                .resolve(&snapshot.join("direct.gguf"))
                .expect("direct entry"),
            None
        );
    }

    #[test]
    fn link_targets_step_out_of_their_canonical_directory_lexically() {
        let parent = Path::new("/hub/models--owner--model/snapshots/commit");
        assert_eq!(
            link_destination(parent, Path::new("../../blobs/hash")),
            Path::new("/hub/models--owner--model/blobs/hash")
        );
        assert_eq!(
            link_destination(parent, Path::new("./../../../blobs/de/hash")),
            Path::new("/hub/blobs/de/hash")
        );
        assert_eq!(
            link_destination(parent, Path::new("/elsewhere/hash")),
            Path::new("/elsewhere/hash")
        );
    }

    #[cfg(windows)]
    #[test]
    fn link_targets_resolve_against_verbatim_windows_paths() {
        let parent = Path::new(r"\\?\C:\hub\models--owner--model\blobs");
        assert_eq!(
            link_destination(parent, Path::new(r"..\..\blobs\de\hash")),
            Path::new(r"\\?\C:\hub\blobs\de\hash")
        );
    }

    #[test]
    fn repository_without_blobs_resolves_nothing() {
        let temporary = tempfile::tempdir().expect("temporary root");
        fs::write(temporary.path().join("file"), b"x").expect("file");
        let resolver = RepositoryBlobs::open(temporary.path()).expect("repository");
        assert_eq!(
            resolver
                .resolve(&temporary.path().join("file"))
                .expect("file"),
            None
        );
    }
}
