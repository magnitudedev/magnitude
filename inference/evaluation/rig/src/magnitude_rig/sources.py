"""What a run builds: the working tree of the git worktree that contains the current directory
(`checkout`), or a git ref, as a keyed source. Never the tree mrig itself was launched from (its
`--project`): an agent in a worktree that runs another checkout's mrig builds its own worktree,
and a command run outside any git worktree is refused, for `worktree` and a ref alike.

Every source states what it is as `branch@commit (dirty|clean)` (`Source.described`): each run's
start line shows it and its record keeps it, with the tree it came from.

Each source has a key, which a host's checkouts record as the source last installed into them
(`host/agent.py`): a run claims a free checkout last built from its key when there is one, so
the next run of the same source transfers and rebuilds nothing, and otherwise one last built
from another source, rebuilding only what differs. The working tree's key names the checkout's
directory and its path. Opening it captures just its manifest before planning. Even slow
transfers, retries and moves then read the same files until the run ends. A ref is materialized
for the run in a temporary directory with `git archive` of its `inference/` tree, keeping file
times (the commit time), and removed when the run ends.
The working tree's `evaluation/` tools (the references, the benchmark, the fixtures) replace
the ref's, so two sources are always measured by the same tools, and a ref from before any of
them still runs them; the host steps of every source run the controller's own host package
(`engine.host_module`), never the one in the tree it builds. The harness is the exception: it is
versioned with the executor it drives, so a ref keeps its own (`evaluation/harness`, with the
lock its workspace pins), and each instrument reads what either harness records. The ref's key
is its commit and a digest of the tools overlaid on it (the venv synced from them is the
checkout's), so runs of one ref with the same tools find the checkout they
last built.
"""

import errno
import functools
import hashlib
import io
import itertools
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from .build import BuildIdentity, identify
from .sync import manifest, mirrored

TOOLS = "evaluation"
HARNESS = "evaluation/harness"
WORKTREE = "worktree"


class SourceUnavailable(Exception):
    """A source cannot be resolved, captured or built with the evaluation harness."""


@dataclass(frozen=True)
class Source:
    name: str  # `worktree` or the ref as given
    key: str
    directory: Path
    paths: tuple[str, ...]
    identity: BuildIdentity
    branch: str  # the worktree's branch (`HEAD` when detached), or the ref as given
    tree: Path  # the worktree it was staged from: its own tree, or a ref's tools
    # Digest of the non-overlaid workspace tree (`inference/` outside `evaluation/`, plus
    # `evaluation/harness/`), so pure-Python `evaluation/` edits never bust Rust binary caches.
    rust_tree_key: str | None = None
    tools_key: str | None = None

    # Private worktree copies have no .git. Check their files, never revisit
    # the live checkout when deciding whether to move or restart a transfer.
    _captured: tuple | None = field(default=None, repr=False)

    def current(self) -> bool:
        """Whether staging the source now would send what it was read as (`identity`): always for
        a ref, and for worktree inputs while the selected files remain unchanged."""
        if self.name != WORKTREE:
            return True
        try:
            if self._captured is not None:
                return _stamps(self.directory, self.paths) == self._captured
            if identify(self.directory) != self.identity:
                return False
            return self.rust_tree_key is None or (
                manifest_keys(self.directory, self.paths, self.identity.commit)
                == (self.rust_tree_key, self.tools_key)
            )
        except (subprocess.CalledProcessError, OSError, SourceUnavailable):
            return False

    def described(self) -> str:
        """`branch@commit (dirty|clean)`."""
        state = "clean" if self.identity.dirty_digest is None else "dirty"
        return f"{self.branch}@{self.identity.commit[:9]} ({state})"


@functools.cache
def checkout() -> Path:
    """The `inference/` tree of the git worktree that contains the current directory: what
    `worktree` builds and whose tools a ref is measured by. SourceUnavailable outside a git
    worktree, or in one with no `inference/` workspace."""
    found = subprocess.run(["git", "-C", str(Path.cwd()), "rev-parse", "--show-toplevel"], capture_output=True)
    if found.returncode != 0:
        raise SourceUnavailable(f"{Path.cwd()} is not inside a git worktree: run mrig from the worktree "
                                "whose tree it builds")
    tree = Path(found.stdout.decode().strip()) / "inference"
    if not (tree / "Cargo.toml").is_file():
        raise SourceUnavailable(f"{tree.parent} has no inference/ workspace: run mrig from a magnitude worktree")
    return tree


def _git(*arguments: str) -> bytes:
    result = subprocess.run(["git", "-C", str(checkout().parent), *arguments], capture_output=True)
    if result.returncode != 0:
        raise SourceUnavailable(f"git {' '.join(arguments)}: {result.stderr.decode().strip()}")
    return result.stdout


def manifest_keys(directory: Path, paths: tuple[str, ...], commit: str) -> tuple[str, str]:
    """Partition one reading of the actual mirror, independent of git's staging and path order.

    Git's dirty digest remains the run's build identity. It does not distinguish an untracked
    file from a symlink containing the same text, or executable from non-executable. Frame
    every input separately, including its kind, and never follow symlink targets.
    """
    workspace = hashlib.sha256(commit.encode())
    tools = hashlib.sha256()
    for path in sorted(paths):
        digest = tools if _overlaid(path) else workspace
        full = directory / path
        info = full.lstat()
        digest.update(os.fsencode(path) + b"\0")
        if stat.S_ISLNK(info.st_mode):
            digest.update(b"L" + os.fsencode(os.readlink(full)) + b"\0")
        elif stat.S_ISREG(info.st_mode):
            # Git records the owner's execute bit, independent of checkout umask.
            digest.update(b"X" if info.st_mode & stat.S_IXUSR else b"F")
            digest.update(info.st_size.to_bytes(8, "big"))
            with full.open("rb") as stream:
                while chunk := stream.read(1024 * 1024):
                    digest.update(chunk)
        else:
            raise SourceUnavailable(f"unsupported source input: {path}")
    return workspace.hexdigest()[:16], tools.hexdigest()[:16]


def worktree() -> Source:
    """Describe the live tree. Use opened() to hold the inputs across a run."""
    tree = checkout()
    return _worktree(tree, tree, tuple(manifest(tree)), identify(tree), _branch())


def _branch() -> str:
    return _git("rev-parse", "--abbrev-ref", "HEAD").decode().strip()


def _worktree(tree: Path, directory: Path, paths: tuple[str, ...],
              identity: BuildIdentity, branch: str) -> Source:
    key = f"{tree.parent.name}-{hashlib.sha256(str(tree.resolve()).encode()).hexdigest()[:10]}"
    rust, tools = manifest_keys(directory, paths, identity.commit)
    return Source(WORKTREE, key, directory, paths, identity, branch, tree.parent, rust, tools,
                  _stamps(directory, paths) if directory != tree else None)


def _overlaid(path: str) -> bool:
    """Whether the working tree's copy of `path` replaces a ref's: every evaluation tool but
    the harness."""
    return path.startswith(TOOLS + "/") and path != HARNESS and not path.startswith(HARNESS + "/")


@functools.cache
def descends(commit: str, ancestor: str) -> bool:
    """Whether `commit` is `ancestor` or descends from it; False when either is unknown here."""
    return subprocess.run(["git", "-C", str(checkout().parent), "merge-base", "--is-ancestor", ancestor, commit],
                          capture_output=True).returncode == 0


@functools.cache
def distance(commit: str, ancestor: str) -> int | None:
    """How many commits `commit` lies ahead of `ancestor` (0 when equal); None when `ancestor`
    is not an ancestor of `commit` or either is unknown here."""
    if not descends(commit, ancestor):
        return None
    if commit == ancestor:
        return 0
    result = subprocess.run(
        ["git", "-C", str(checkout().parent), "rev-list", "--count", f"{ancestor}..{commit}"],
        capture_output=True, text=True,
    )
    return int(result.stdout.strip()) if result.returncode == 0 else None


def commit(ref: str) -> str:
    return _git("rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}").decode().strip()


@contextmanager
def ref(name: str) -> Iterator[Source]:
    """The ref's `inference/` tree, its harness its own and its other evaluation tools this
    worktree's, for as long as it is open."""
    resolved = commit(name)
    members = tomllib.loads(_git("show", f"{resolved}:inference/Cargo.toml").decode())
    if HARNESS not in members["workspace"]["members"]:
        raise SourceUnavailable(
            f"{name} ({resolved[:12]}) predates the evaluation harness: its workspace does not "
            f"list {HARNESS}"
        )
    with _opened(name, resolved) as source:
        yield source


def _extract(archive: bytes, directory: Path) -> None:
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        kept = []
        for member in tar.getmembers():
            if member.name in (TOOLS, HARNESS) and not member.isdir():
                raise SourceUnavailable(f"ref directory replaced by a link or file: {member.name}")
            if mirrored(member.name) and not _overlaid(member.name):
                kept.append(member)
        tar.extractall(directory, kept, filter="data")


def _stamps(root: Path, paths: tuple[str, ...] | tuple[Path, ...]) -> tuple:
    """Catch in-place edits (even edit-then-restore), replacement and mode changes."""
    return tuple((s.st_dev, s.st_ino, s.st_mode, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
                 for s in (os.lstat(root / path) for path in paths))


@functools.cache
def _clonefile():
    # Python 3.12's macOS copy2 copies data, even on copy-on-write volumes.
    if sys.platform == "darwin":
        import ctypes
        return ctypes.CDLL(None, use_errno=True).clonefileat
    return None


@contextmanager
def _parent(root: Path, parent: Path, *, create: bool) -> Iterator[int]:
    """Pin each component before descending. A rename cannot redirect a copy."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(root, flags)
    try:
        for part in parent.parts:
            try:
                child = os.open(part, flags, dir_fd=fd)
            except FileNotFoundError:
                if not create:
                    raise
                os.mkdir(part, dir_fd=fd)
                child = os.open(part, flags, dir_fd=fd)
            except OSError as error:
                if error.errno in (errno.ELOOP, errno.ENOTDIR):
                    raise SourceUnavailable(f"directory replaced by a link or file: {parent}") from error
                raise
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _copy_file(src: Path, dst: Path, source_fd: int, target_fd: int) -> None:
    if clone := _clonefile():
        import ctypes
        if clone(source_fd, os.fsencode(src.name), target_fd, os.fsencode(dst.name), 1) == 0:
            return  # CLONE_NOFOLLOW preserves a symlink as a link.
        code = ctypes.get_errno()
        if code not in (errno.EXDEV, errno.ENOTSUP, errno.ENOSYS):
            raise OSError(code, os.strerror(code), src)
    info = os.stat(src.name, dir_fd=source_fd, follow_symlinks=False)
    if stat.S_ISLNK(info.st_mode):
        os.symlink(os.readlink(src.name, dir_fd=source_fd), dst.name, dir_fd=target_fd)
        return
    if not stat.S_ISREG(info.st_mode):
        raise SourceUnavailable(f"unsupported source input: {src}")
    with os.fdopen(os.open(src.name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=source_fd), "rb") as reader:
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
        with os.fdopen(os.open(dst.name, flags, 0o600, dir_fd=target_fd), "wb") as writer:
            shutil.copyfileobj(reader, writer)
            writer.flush()
            os.fchmod(writer.fileno(), stat.S_IMODE(info.st_mode))
            os.utime(writer.fileno(), ns=(info.st_atime_ns, info.st_mtime_ns))


def _capture(tree: Path, directory: Path, name: str, resolved: str | None) -> Source | None:
    """Copy the worktree or its tool overlay within one stable manifest window."""
    def selected() -> tuple[str, ...]:
        listed = manifest(tree)
        if resolved is None:
            return tuple(listed)
        if TOOLS in listed or HARNESS in listed:
            raise SourceUnavailable("evaluation or its harness was replaced by a link or file")
        return tuple(path for path in listed if _overlaid(path))

    paths = selected()
    # Renaming a whole directory away and back leaves every child stamp
    # untouched. Observe its parents too, but never descend into excluded
    # trees such as target/ whose contents change throughout a build.
    parents = tuple(sorted({p for path in paths for p in Path(path).parents}))
    directories = _stamps(tree, parents)
    for parent, (_, _, mode, *_) in zip(parents, directories, strict=True):
        if not stat.S_ISDIR(mode):
            raise SourceUnavailable(f"source directory replaced by a link or file: {parent}")
    before = _stamps(tree, paths)
    identity = identify(tree) if resolved is None else BuildIdentity(resolved, None)
    branch = _branch() if resolved is None else name
    # Keep two handles per group, regardless of tree depth or file count.
    ordered = sorted(paths, key=os.path.dirname)
    for group, children in itertools.groupby(ordered, key=os.path.dirname):
        parent = Path(group)
        with (_parent(tree, parent, create=False) as src,
              _parent(directory, parent, create=True) as dst):
            for path in children:
                _copy_file(tree / path, directory / path, src, dst)
    if resolved is None and (identify(tree) != identity or _branch() != branch):
        return None
    if (selected() != paths or _stamps(tree, paths) != before
            or _stamps(tree, parents) != directories):
        return None
    # Compute both cache keys outside the optimistic window, from the same
    # private files every transfer and retry will use.
    if resolved is None:
        return _worktree(tree, directory, paths, identity, branch)
    staged = tuple(sorted(
        path.relative_to(directory).as_posix() for path in directory.rglob("*")
        if path.is_symlink() or not path.is_dir()
    ))
    if tuple(filter(_overlaid, staged)) != tuple(sorted(paths)):
        raise SourceUnavailable("staged evaluation tools differ from the selected overlay")
    rust_key, tools_key = manifest_keys(directory, staged, resolved)
    key = f"ref-{resolved[:12]}-{tools_key[:10]}"
    return Source(name, key, directory, staged, identity, branch, tree.parent, rust_key, tools_key)


@contextmanager
def _opened(name: str, resolved: str | None) -> Iterator[Source]:
    tree = checkout()
    archive = _git("archive", "--format=tar", f"{resolved}:inference") if resolved else None
    for _ in range(3):
        with tempfile.TemporaryDirectory(prefix="mrig-source-") as temporary:
            directory = Path(temporary)
            try:
                if archive is not None:
                    _extract(archive, directory)
                source = _capture(tree, directory, name, resolved)
            except (FileNotFoundError, NotADirectoryError):
                continue  # renamed or deleted during capture
            except (OSError, subprocess.CalledProcessError) as error:
                raise SourceUnavailable(f"cannot capture {tree}: {error}") from error
            if source is not None:
                del archive
                yield source
                return
    raise SourceUnavailable(f"{tree} changed repeatedly during source capture: run it again")


def opened(name: str) -> AbstractContextManager[Source]:
    """The named source (`worktree` or a git ref), for as long as a run needs it."""
    return _opened(name, None) if name == WORKTREE else ref(name)
