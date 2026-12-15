"""One Linux Cargo build and its compiler daemon share a private checkout alias.

Only system utilities run before dropping back to the invoking account. The
namespace's PID 1 owns the build: if it dies the kernel reaps the whole daemon
tree, and the private mounts (including its socket filesystem) disappear.
"""

import json
import os
import socket
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path

from .setup import CARGO_HOME, _private_directory

MODULE = "magnitude_rig.host.build_namespace"
CHECKOUT = str(CARGO_HOME / "checkout")
_RUNTIME = str(CARGO_HOME / "build-runtime")
_SYSTEM_ENV = {"PATH": "/usr/bin:/bin", "LANG": "C"}

# No package code, request environment or Cargo argv at elevated privilege.
# Pin and validate both destinations before mounting via the open directory
# handles. --no-canonicalize prevents mount from reopening a changed pathname.
_MOUNT = """
cd /
test "$SUDO_UID" -ne 0
exec 3<"$1" 4<"$2" 5<"$3"
for fd in 3 4 5; do
    test -d "/proc/self/fd/$fd"
    test "$(/usr/bin/stat -Lc %u /proc/self/fd/$fd)" = "$SUDO_UID"
done
test "$(/usr/bin/readlink /proc/self/fd/3)" = "$1"
test "$(/usr/bin/readlink /proc/self/fd/4)" = "$2"
test "$(/usr/bin/readlink /proc/self/fd/5)" = "$3"
/usr/bin/mount -n --no-canonicalize --bind /proc/self/fd/3 /proc/self/fd/4
/usr/bin/mount -n --no-canonicalize -t tmpfs -o "nodev,nosuid,noexec,mode=700,uid=$SUDO_UID,size=1m" tmpfs /proc/self/fd/5
exec 3<&- 4<&- 5<&-
shift 3
exec /usr/bin/setpriv --reuid="$SUDO_UID" --regid="$SUDO_GID" --init-groups --no-new-privs -- "$@"
"""


def _command(checkout, *command):
    return [
        "/usr/bin/sudo", "-n", "/usr/bin/unshare", "--mount", "--propagation", "private",
        "--pid", "--fork", "--kill-child", "--mount-proc", "--",
        "/bin/sh", "-ec", _MOUNT, "mrig-bind", checkout, CHECKOUT, _RUNTIME, *command,
    ]


@contextmanager
def channel(leases):
    """Queue the checkout locks on stdin before sudo can close extra descriptors.

    A queued descriptor holds the same open file description as the runner.
    The unprivileged PID 1 keeps the leases through daemon shutdown.
    """
    reader, writer = socket.socketpair()
    with reader, writer:
        if not leases:
            raise RuntimeError("namespace build has no checkout lease")
        socket.send_fds(writer, [bytes([len(leases)])], leases)
        yield reader, writer


def receive(stream):
    """Read the leases before JSON. Reject relayed or truncated descriptors."""
    with socket.socket(fileno=os.dup(stream.fileno())) as reader, ExitStack() as locks:
        count, fds, flags, _ = socket.recv_fds(reader, 1, 255)
        for fd in fds:
            locks.callback(os.close, fd)
        if not fds or count != bytes([len(fds)]) or flags & socket.MSG_CTRUNC:
            raise RuntimeError("namespace build lost its checkout lease")
        return supervise(*json.load(stream))


def available() -> bool:
    """Probe the actual private mounts before selecting a canonical build key."""
    if not sys.platform.startswith("linux") or not os.getuid():
        return False
    try:
        if not _private_directory(CARGO_HOME) or CARGO_HOME.resolve() != CARGO_HOME:
            return False
        if any(os.path.lexists(p / ".cargo") for p in (CARGO_HOME, *CARGO_HOME.parents)):
            return False
        for path in (Path(CHECKOUT), Path(_RUNTIME)):
            path.mkdir(mode=0o700, exist_ok=True)
            if not _private_directory(path) or any(path.iterdir()):
                return False
        # sudo configurations that relay stdin cannot transfer file descriptions.
        probe = ("import socket,sys; m,f,_,_=socket.recv_fds(socket.socket(fileno=0),1,1); "
                 "sys.exit(m!=bytes([1]) or len(f)!=1)")
        with open(os.devnull, "rb") as lease, channel([lease.fileno()]) as (reader, writer):
            writer.shutdown(socket.SHUT_WR)
            return subprocess.run(
                _command(CHECKOUT, "/usr/bin/python3", "-I", "-S", "-c", probe),
                env=_SYSTEM_ENV, timeout=3, stdin=reader,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            ).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def launch(package: str, checkout: str, argv: list, env: dict) -> tuple[list, dict, str]:
    """After key selection, a namespace failure must fail the build, never change paths."""
    cmd = _command(checkout, "/usr/bin/python3", "-I", "-S", package, MODULE)
    return cmd, dict(_SYSTEM_ENV), json.dumps([argv, env])


def _cache(cache, operation, env):
    try:
        subprocess.run([cache, operation], env=env, stdin=subprocess.DEVNULL,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10, check=True)
        return True
    except (OSError, subprocess.SubprocessError) as error:
        print(f"agent: private sccache {operation} failed ({error})", file=sys.stderr, flush=True)
        return False


def supervise(argv, env):
    local = env["MAGNITUDE_LOCAL_CHECKOUT"]
    if os.getuid() == 0 or os.getpid() != 1 or not os.path.samefile(local, CHECKOUT):
        raise RuntimeError("private Cargo checkout not installed")
    os.chdir(os.path.join(CHECKOUT, "src"))
    env["PWD"] = os.getcwd()
    # A shared daemon would compile against another slot's namespace.
    # Only WebDAV may be shared between these independent writers. With a
    # single backend sccache awaits each PUT before returning from compile.
    for name in ("SCCACHE_DIR", "SCCACHE_CACHE_SIZE", "SCCACHE_MULTILEVEL_CHAIN", "SCCACHE_SERVER_PORT"):
        env.pop(name, None)
    env["SCCACHE_SERVER_UDS"] = os.path.join(_RUNTIME, "server.sock")
    cache = env.get("MAGNITUDE_SCCACHE", "sccache")
    active = (cache not in ("", "0", "false", "False") and env.get("SCCACHE_WEBDAV_ENDPOINT")
              and _cache(cache, "--start-server", env))
    if not active:
        env["MAGNITUDE_SCCACHE"] = "0"
    try:
        return subprocess.run(argv, env=env, stdin=subprocess.DEVNULL).returncode
    finally:
        if active:
            _cache(cache, "--stop-server", env)


if __name__ == "__main__":
    sys.exit(receive(sys.stdin))
