"""A stable physical Cargo cwd across hosts with different checkout volumes.

Cargo and sccache observe the cwd, workspace wrapper and target by absolute
path. Keep staging, output hard links and checkout eviction on the original
volume. Only the cwd is a directory here, with each child a link to the
checkout held by the build.
"""

import os
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from . import setup


def _root():
    return setup.CARGO_HOME / "mrig-checkouts"


def _linux_checkout():
    # Root-owned Linux containers cannot create a private build namespace.
    # Their first slot must nevertheless use the same path as namespaced
    # machines. Keep the empty mountpoint itself intact across builds.
    if sys.platform == "linux" and os.getuid() == 0:
        from .build_namespace import CHECKOUT
        return Path(CHECKOUT)
    return None


def inherits_config(path):
    """Only src/.cargo travels with the checkout. An ancestor config would vanish."""
    path = Path(path)
    return any(setup.custom_config(parent / ".cargo") for parent in (path, *path.parents))


def available():
    root = _root()
    shared = _linux_checkout()
    return (
        os.path.lexists(root)
        and setup._private_directory(setup.CARGO_HOME)
        and setup._private_directory(root)
        and (shared is None or (shared.exists() and setup._private_directory(shared)))
        and not any(os.path.lexists(parent / ".cargo") for parent in (root, *root.parents))
    )


def prepare():
    _root().mkdir(mode=0o700, exist_ok=True)
    if shared := _linux_checkout():
        shared.mkdir(mode=0o700, exist_ok=True)
    if not available():
        raise RuntimeError("mrig checkout directory is not private or inherits Cargo configuration")


def _unlink_view(view, keep):
    """An interrupted build may leave its links. Never recursively delete a real directory."""
    source = view / "src"
    if not setup._private_directory(view):
        raise RuntimeError(f"unsafe mrig checkout projection: {view}")
    if os.path.lexists(source):
        if not setup._private_directory(source):
            raise RuntimeError(f"unsafe mrig source projection: {source}")
        for path in source.iterdir():
            # Cargo may synthesize a lockfile in an unlocked scratch workspace.
            if not path.is_symlink() and not (path.name == "Cargo.lock" and path.is_file()):
                raise RuntimeError(f"unexpected file in mrig source projection: {path}")
            path.unlink()
        source.rmdir()
    for name in ("target", "provenance"):
        path = view / name
        if path.is_symlink():
            path.unlink()
    if keep:
        if any(view.iterdir()):
            raise RuntimeError(f"occupied mrig checkout projection: {view}")
    else:
        view.rmdir()


@contextmanager
def projection(checkout, check_stop):
    """A slot name has a single view even across independently configured rig roots."""
    import fcntl

    from .agent import POLL_SECONDS

    actual = Path(checkout).absolute()
    if not available() or inherits_config(actual) or not re.fullmatch(r"slot-[0-9]+", actual.name):
        raise RuntimeError(f"cannot project mrig checkout: {actual}")
    shared = _linux_checkout() if actual.name == "slot-0" else None
    slot = _root() / actual.name
    view = shared or slot
    with slot.with_suffix(".lock").open("a") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                check_stop()
                time.sleep(POLL_SECONDS)
        check_stop()  # A stop during the last sleep must leave the old view intact.
        if os.path.lexists(view):
            _unlink_view(view, keep=bool(shared))
        view.mkdir(mode=0o700, exist_ok=bool(shared))
        try:
            (actual / "target").mkdir(exist_ok=True)
            for name in ("target", "provenance"):
                (view / name).symlink_to(actual / name)
            source = view / "src"
            source.mkdir(mode=0o700)
            for child in (actual / "src").iterdir():
                (source / child.name).symlink_to(child)
            # Cargo shares this open file description. Close, never LOCK_UN:
            # if the runner dies its child must retain the lease until exit.
            yield str(view), lock
        finally:
            _unlink_view(view, keep=bool(shared))
