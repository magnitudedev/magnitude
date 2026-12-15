"""The rig's host agent: one detached runner per run, carrying out the run's plan and taking and
releasing typed holds on the host for it.

Deployed with the rest of the host package (`connection.connect`) and run with the host's
system Python, so it is a single standard-library file (Python 3.9+) importing nothing from
this package: it also runs alone. The package is named by its content, so callers of other
versions never replace one another's, and a runner records the agent it runs (`runner.json`,
[`invocation`]), which its follow and stop use.

    agent.py start   --root R --run ID   (prints {"staging"}; then the plan on stdin; prints
                                          {"agent", "pid"}; or, once started, {"started"})
    agent.py follow  --root R --run ID --after SEQ
    agent.py stop    --root R --run ID [--queued]
    agent.py fetched --root R --run ID [--wait]
    agent.py status  --root R [--ahead-of ID] [--env JSON] [--source KEY ...]
    agent.py install --from S --to D

A hold is what a phase of a run needs from the host. Kinds, and which conflict:

    build         compiling             conflicts with timed
    device        running on the GPU    conflicts with device, timed
    timed         measuring             conflicts with build, device, timed
    models        the shared model store, while acquiring into it
    install       installing a source into a checkout (and evicting): conflicts with timed
    checkout:NAME one checkout (its source, build target and caches), while the run installs
                  and builds there (and runs its jobs there, for a side whose jobs read it):
                  the run's alone, or shared with the runs of its tree and
                  build (below); never requested, only claimed (`checkout`), so it never
                  waits; eviction never removes a checkout with a live hold
    output:KEY    a build output (below), while the run's later steps read it: shared by every
                  live run of its tree and build; claimed with the checkout, never requested

Kinds conflict only as listed (`models` with itself); holds of one session never conflict with
each other. Requests are served in arrival order: a request is granted when no live hold
conflicts with it and no live earlier request does. A session claims its checkouts first, then
takes its holds in the order install (released before any other), build, models, device or
timed, and requests device or timed only while holding no build or models hold, so no two
sessions ever wait on each other.

Every request and hold is an entry `<root>/rig/entries/<sequence>-<pid>-<n>.json`, which its
session keeps open under an exclusive OS lock. POSIX children retain the checkout locks
while they use those slots, even if the runner dies. An entry whose lock can be taken has
no remaining owner and is removed by whoever looks next. Entries are created, changed
and judged only under `<root>/rig/guard.lock`. A device or timed hold also takes
`<root>/lock`, the device lock other tools on the host take.

A run's life on the host does not depend on its caller. Everything the caller provides (each
side's source, the request's files) is in the run's directory before `start`, and the runner's
only waits are on host holds. `start` holds the run's directory for its caller while it stages
it (`stage.lock`, taken before it prints `staging`), so nothing evicts a stage before its run
starts. The caller then sends the plan, or closes the connection without one when it stopped
or died, and the directory is a gone run's. Given the plan, `start` writes it to the run's
directory and starts the runner in a session of its own, detached from the connection that
started it, and returns once the runner owns the run, so one lock or the other holds the
directory throughout. A later `start` of the run (its caller retrying a lost connection)
supersedes an earlier one still waiting for its plan, which a silent link loss would keep
waiting for hours; one starting the runner it waits for. The runner carries out
the plan's operations in order, each event numbered in `events.jsonl` and each phase's output
in `logs/<phase>.log`:

    {"op": "phase", "phase": P}
    {"op": "checkout", "side": S, "source": KEY, "tree": TREE, "build": B, "output": O,
     "fallback": N, "commit": C, "seconds": T} claim a checkout for side S (below), whose
                                              tree is TREE (`engine.tree_key`), whose build
                                              is of the steps B names (their targets and
                                              profiles) from commit C, N the bytes it needs
                                              where this host has measured none and T the
                                              seconds its caller priced it at, and hold its
                                              build output O; later operations name their
                                              directories `{checkout:S}` and `{output:S}`
    {"op": "hold", "kind": K}                 events: waiting (blocking: [entry, ...]), held
    {"op": "release", "kind": K}
    {"op": "evict", "side": S, "host": H}     make room for the builds (below): waits, its
                                              install hold released, while live runs' checkouts
                                              will cover it (events: waiting, held); fails the
                                              run when even they cannot
    {"op": "run", "argv": [...], "cwd": C, "env": {...}, "input": S,
     "check": B, "job": J, "capture": NAME, "stdout_to": PATH, "unless": PATH,
     "install": S, "tests": PATH}
                                              events: output, exited. `check` fails the run
                                              on a nonzero exit; `job` records the exit code
                                              as that job's; `capture` keeps the last stdout
                                              line as `{capture:NAME}` in later operations;
                                              `stdout_to` writes the stdout to PATH; `unless`
                                              skips the step (a note) where PATH exists;
                                              `install` names the side whose checkout the
                                              step installs, skipped (a note) when the side
                                              shares a checkout its tree is installed in;
                                              `tests` writes the test executables the
                                              build's cargo steps produced to PATH first
                                              (`{"tests": [[executable, manifest, target,
                                              kind], ...], "build_scripts": {out_dir:
                                              script or null}}`)
    {"op": "built", "side": S, "release": R,  complete the build's output (the executables
     "provenance": P}                         build provenance record P kept); record the
                                              units the build's cargo steps reference, trim
                                              the checkout's target to what its kept builds
                                              reference, record its bytes and the build's
                                              seconds by its warmth; with R,
                                              release the checkout (without it, a job of
                                              the side reads it: held until the run ends);
                                              then keep the rig's checkouts within its
                                              share (below); a side sharing its checkout
                                              does none of it but the output and release

Every job captures its own hang. Its processes are told a directory, `logs/stacks/` of the run
(`STACKS`); a process that reports on SIGUSR1 (the engine's diagnostics, which every harness and
the watcher's tests install) creates `stacks-<pid>.txt` there once its handler is in place, so
the runner signals only processes that will not die of it, and only the job's own (its process
group). The runner asks each such process once for its report (`Watch`), which the process
appends to its file without stopping: when the run's held time passes its estimate, or when a
test binary's results stop for `STALL_FACTOR` times the longest gap between its recent results
(at least `STALL_FLOOR`). Each ask is an event (`stacks`), which the caller shows and names in
the run's report; with reason to ask and no process to ask, it says that once instead.

A step ends with its command's exit: its process group is killed then, and its output waited for
only `OUTPUT_GRACE_SECONDS` more (a process that left the group may hold it open; that is said).
A logged line keeps its first `LINE_HEAD` bytes and its last `LINE_TAIL`, what lies between
counted: a test's assertion printed whole, gigabytes on one line, would otherwise hold the caller,
which streams every line, minutes behind a run long ended. A step whose output is read
(`capture`, `stdout_to`) is kept whole.

The run ends after its last operation, at the first failure, or on `stop`: the runner kills
its command's whole process group, withdraws its entries, writes `ended.json` (each job's
exit code, each phase's seconds, the failure if any, `moved` in it when `stop --queued` ended
the run) and the `ended` event, and exits.
`follow` prints the events after a sequence number until `ended` (output only as it is written
from then on: each phase's log keeps what came before), so a caller that loses its connection
follows again from the last event it saw; `fetched` removes the directory of an ended run once
the caller has fetched it. The runner withdraws every entry before it records its end, so an
ended run holds nothing of the host while its caller fetches it.

Each checkout lives in `<root>/checkouts/<NAME>/` and belongs to no source. A run builds a
tree (`tree`: its source, commit and changes, `engine.tree_key`) with a build (B, below). It
shares the checkout live runs hold for that same tree and build once they have installed it:
its install is skipped (the bytes are those already there), and its build waits on cargo's
lock for theirs and finds every unit fresh, so a tree is built once however many runs of it a
host holds. No run shares a checkout with itself (its sides each claim their own) or with a
run of another tree or build. All sides reserve their checkouts together under the guard.
For an exclusive build the run claims the checkout no live run holds that is
warmest among those that fit: one that has built B and holds its tree, then one that has built B (its
dependencies, profiles and features are there, so only the workspace units that differ
rebuild), then one that holds its tree, then one last installed from its source (`source`),
then the most recently claimed. If retaining any of those would prevent a build that fits
cold, it claims a new slot so normal eviction can reclaim the others. It holds its checkout
until its build ends (its run ends, for a side a job of which reads the checkout), so no
other tree is installed or built there while it does. The run's install rewrites only the files whose
bytes differ, each with the time it is written, so cargo, whose freshness is by file time
against its last build in that same directory, rebuilds exactly what differs from whatever
source the checkout last held, and the build's provenance proves each workspace unit against
the bytes now there (`provenance.py`); once installed, the checkout records the tree (`tree`).
The directory never changes, so neither do the paths cargo keys artifacts and build scripts
by.

Unless a job of its side reads the checkout (one that runs cargo there, e.g. a test suite whose
documentation tests compile from the source when they run), nothing reads a checkout once its
build has ended: the run's later steps (acquiring its model, its jobs) read the build's output,
`<root>/outputs/<tree>-<build>/`, which no later install or build changes, so the checkout is
released as the build ends and another tree can install and build there while those steps
queue and run. Once the side's install has written its tree, the
output gets that tree as `src`, its files hard-linked (an install replaces a file whole, so a
link keeps the bytes it was made of); the build's environment (`venv`) is synced there by the
build itself, without editable installs, so it names no checkout. When the build ends, the
output gets every executable of the target's profile and example directories and every test
executable the build's cargo steps produced, linked at their paths under its `target`, and the
list of those test executables with their packages' directories and their ledger keys
(`binary_key`) in its `src` (`TESTS`), and is complete (`OUTPUT_DONE`): a run of the same tree
and build that finds it complete reuses it.
Its `src` and `target` are each made aside and moved in under the guard, so the first run to
finish one gives it and an output is never completed from parts; one no live run holds that
is not complete was left by a run that died making it, and is discarded before it is held.
Every executable an output holds is verified at the build's end (`provenance.py`: the job's,
each of the profile and example directories, and each test executable the build produced),
and a verified one read nothing of its source tree at compile time, so an output runs as its
checkout would have. Every live run of the output's tree
and build holds it; the last to end removes it, and the disk owner removes any no live run
holds (one whose run died).

A target keeps what its builds reference and nothing else. The runner carries out each cargo
build step with cargo's JSON messages, showing each diagnostic as the step's own format would
and collecting every unit the step references, fresh or built (its artifacts, an uplifted one by
its unit's hashed entry, and its build scripts' output directories). After the build, `built` keeps that set as B's in the checkout (`references`, the latest `BUILDS_KEPT` builds), and removes from the target's
`deps`, `build` and `examples` directories every hashed artifact no kept build references; a
unit removed that a later build needs is one cargo rebuilds (its outputs are missing), so
trimming never makes a build wrong. A checkout therefore holds the units of the builds it
keeps, each once, and keeps check, test and release builds side by side. The units a checkout
held before it first recorded a build's are kept as the oldest build's (`UNRECORDED`) until
`BUILDS_KEPT` builds have been recorded, so recording begins without removing what earlier
builds left warm, and what none of those builds references then goes. Cargo does
not report incremental unit identifiers, and fresh units write nothing there.
Keep each unit's latest completed session across builds, including intervening
release builds. Reclaim abandoned working sessions and superseded copies only
while exclusively held, including before a retry of an interrupted build.
An exclusive checkout exceeding its share of the checkout budget sheds whole
incremental units, oldest writes first, before reclaim considers whole checkouts.
Only the checkout owner trims and records a build. A run sharing the checkout
built nothing of its own.

`used` is touched whenever a checkout is claimed. Before installation the exclusive
owner refreshes a reused target's size after session cleanup. `built` records its
bytes after every build (`size`) and, per build B (the build steps' targets and profiles), in
`<root>/rig/builds/<B>.json`, what a build of B measured on this host: `size`, what the latest
build of B into a cold checkout (its target built from nothing) added, the build's whole size;
and `growth`, the most a build of B into a checkout that keeps B's references added; each
measured before the build's trim, since the build needs room for all it writes. A run sharing
a checkout records none of these, nor its seconds, and neither trims it nor reclaims: it waited
on its holders' build, which records and trims it, and its entry owes no build, so it never
counts among the host's builds, for room, eviction or the CPU `status` reports. What
bounds a build is what it adds (`need`): a checkout that keeps B may add B's `growth`, any other
B's `size`; where this host has measured neither, the claim's `fallback`, the largest size of B
(else of any build) measured on any host the caller placed among; a run sharing a checkout adds
nothing. A claimed checkout's entry carries its need until its build ends, and every building
checkout may still add its need less what it has grown since its starting measurement, so
several runs building at once on one host each count. Eviction (below) removes the least
recently used checkout whenever a build needs the space, and, after every build, until its
checkouts hold no more than its `SHARE` of the volume (or every one left is held): the rig
budgets its own bytes, so what the volume's other users hold never costs it a warm checkout
until a build is actually short of room, and it removes nothing it did not create.

A claim knows how warm its checkout's target is for the run's source (`WARMTH`), and its entry
carries that (`build`) and the seconds its caller priced the build at (`seconds`) until the
side's build ends. `built` then records, with B's measurements, the build's seconds, the commit
it built (`to`, also the checkout's `commit` from then), the commit the checkout last built
before it (`from`, None from a cold target) and whether the checkout kept B's references
before it (`built`): its `builds`, the latest `BUILDS_KEPT`. Whether a build was incremental
(its checkout had built B at an ancestor of its commit) needs the repository, so the caller
judges it from those, as it prices a new run's build from them (`engine.build_seconds`), and
`status` reports what it needs: each side's checkout's `commit` and whether it keeps B, or that
the side would share a live run's checkout (`shared`) and the seconds that run's build still
owes (`owed`), which is all the side waits for. From the live entries
alone, `status` reports the build seconds each live run still owes the host's CPU (`building`):
builds share it, so a run placed beside them builds that much slower.

A run's time so far is two quantities, one definition (`account`): `queued`, every wait of its
session for a hold (`WAITED`), and `held`, the rest, its work. Its estimate is of its work: it
is past its estimate only when its held time is, however long it queued. The runner announces
each change to its waits (`queue` events), so its caller judges it by the same account
(`state.account`). `status` prices each live run by the time it is expected to take still
(`remaining`): its estimate less its held time, so a run queued for a hold keeps what its work
still needs; once past its estimate, as long again as it has taken. A new request waits behind every run that holds or is queued for a hold that
conflicts with it, each once (`waits`).

Each runner owns its run's directory, `<root>/runs/<ID>/`, keeping `session.lock` in it under
an exclusive OS lock for as long as it lives. A directory with `ended.json` is kept until its
caller fetches it; any other directory whose locks (its runner's and its caller's `stage.lock`)
can be taken and that no live entry names (an agent of another version locks none) belongs to
a run that is gone and only holds space, as does one whose caller staged into it and never
started it.

`evict` removes, least recently used first, the checkouts no live run holds and the directories
of gone runs, never an ended one not yet fetched, until the volume has those needs free (and
`reclaim`, after a build, unheld checkouts alone until the rig's are within its `SHARE`,
never waiting), and
reports it (`needed_bytes`, the paths removed relative to the root). Short of it, the run waits
while what the live runs it does not wait ahead of hold would cover its own need: their
checkouts, which come free (evictable, their need no longer due) as those runs end. It waits
without its install hold (no timed hold queues behind it) in a `room` request, whose place in
arrival order is its place among the runs waiting for room: a run counts neither the need nor
the release of those waiting after it, which wait for it in turn, so no two wait on each other.
A run that even every such checkout could not cover is refused before the build starts rather
than filled during it. `status` reports the same accounting for a new run (`room`, and each
side's `need` as measured here), from which its caller estimates its wait for room
(`engine.room_wait`).
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import filecmp
import glob
import hashlib
import itertools
import json
import os
import platform
import re
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from datetime import datetime, timezone

POLL_SECONDS = 0.5
# The environment variable naming the directory a job's processes report their stacks to (the
# engine's `diagnostics::STACKS`).
STACKS = "MAGNITUDE_STACKS"
# A test binary's results stopped this many times the longest gap between its recent results
# (`STALL_RECENT` of them), and at least `STALL_FLOOR` seconds (libtest's own "running for over
# 60 seconds" mark), is a hang to report.
STALL_FACTOR, STALL_RECENT, STALL_FLOOR = 10, 20, 60.0
TEST_RESULT = re.compile(r"^test .+ \.\.\. (ok|FAILED|ignored)")
REPORTS = re.compile(r"^stacks-(\d+)\.txt$")
TERMINATE_GRACE_SECONDS = 10.0
# A logged line's bytes kept: its head, and its last `LINE_TAIL`. A line can be gigabytes (one
# assertion's); streamed whole, its caller shows the job running long after it has ended. A step
# whose output is read (`capture`, `stdout_to`) is kept whole.
LINE_HEAD, LINE_TAIL = 1 << 20, 1 << 10
# How long a command's output may stay open once its process group is killed: past it, a process
# that left the group (a session of its own) holds it, and it is no longer waited for.
OUTPUT_GRACE_SECONDS = 10.0
_WINDOWS = os.name == "nt"
# The signal `stop --queued` sends a runner: it ends recording that it was stopped to move (`Moved`).
MOVE_SIGNAL = "SIGUSR2"
# This agent's module in the deployed host package.
MODULE = "magnitude_rig.host.agent"
# A timed measurement shares its host with nothing that loads it: another run's build, device
# work, source installation (with checkout eviction) or model acquisition.
CONFLICTS = {
    ("build", "timed"),
    ("device", "device"),
    ("device", "timed"),
    ("timed", "timed"),
    ("install", "timed"),
    ("models", "models"),
    ("models", "timed"),
}
DEVICE_KINDS = ("device", "timed")
ENTRY_LOCK_OFFSET = 1 << 30
RUN_LOCK = "session.lock"  # in a run's directory, locked by its runner while it lives
STAGE_LOCK = "stage.lock"  # in a run's directory, locked by `start` while its caller stages it
STAGE_STATE = "stage.json"  # the `start` holding STAGE_LOCK: its pid, and whether it waits for a plan
WAITED = "waited.json"  # in a run's directory: how long its session has waited (`Session._account`)
RUN_LOCKS = (RUN_LOCK, STAGE_LOCK, STAGE_STATE, WAITED)  # a run directory's files the host's processes alone use
# In a run's directory: the plan, the runner's pid and agent, its events, its end and its own output.
PLAN, RUNNER, EVENTS, ENDED = "plan.json", "runner.json", "events.jsonl", "ended.json"
RUNNER_LOG = "runner.log"
# The entries' meaning. Runs of different protocols never share a host's holds: a run enters
# its first request only when no run of another protocol is live, waiting without an entry
# until then, and then judges only its own protocol's entries. Agents of other versions take
# every entry of another protocol to conflict with every request, so a run of another protocol
# that comes later waits on this one whole. No run waits on another protocol's while it holds
# anything (nor while one waits on it), so waits across protocols form no cycle: no run holding
# a checkout waits for the device behind a run of another protocol that, holding its own
# checkout, waits for that one.
PROTOCOL = 8
# The kinds a session claims rather than requests: a checkout, while it builds there (or its jobs
# read it), and a build output, while its jobs read it.
CLAIMED = ("checkout:", "output:")
# In `<root>/outputs/<key>/`: a build's output (`Runner.materialize`), complete once
# `OUTPUT_DONE` is published last under the guard, retained under disk-aware LRU eviction.
OUTPUTS, OUTPUT_DONE, OUTPUT_PROVENANCE, OUTPUT_USED, TESTS = (
    "outputs", "complete", "provenance.json", "used", "tests.json"
)
# Bounded disk-aware LRU cache for completed, verified outputs (`Session._reclaim_outputs`):
# at most `OUTPUT_CACHE_MAX_BYTES` and at most `OUTPUT_CACHE_SHARE` of the volume.
OUTPUT_CACHE_MAX_BYTES = 10 * (1 << 30)
OUTPUT_CACHE_SHARE = 0.1
_TOOLCHAIN_CACHE: dict = {}
# Cargo's target kinds whose test executable is named by `--<kind> NAME`; every other kind (lib,
# rlib, proc-macro, cdylib...) is the package's library, `--lib`.
NAMED_KINDS = ("bin", "test", "bench", "example")


def target_kind(kinds: list) -> str:
    """The kind of a cargo target (its `kind` list, as cargo's messages and metadata give it):
    one of `NAMED_KINDS`, or `lib`."""
    return next((kind for kind in kinds if kind in NAMED_KINDS), "lib")


def binary_key(package: str, kind: str, name: str) -> str:
    """A test executable's name across builds: its package's directory in the workspace, its
    target kind and its target name (`engine/kernels:test:routed`), the ledger's key
    (`ledger.py`)."""
    return "%s:%s:%s" % (package, kind, name)
# In a checkout: the key of the source last installed into it, and the tree it holds once installed.
SOURCE, TREE = "source", "tree"
# In a checkout: for each build (`engine.build_key`) it keeps, the units its latest build
# referenced and when (`Runner._units`); the target holds those units and nothing else. Its
# format's version is in its name: a checkout whose references another format wrote has
# recorded none of this one's, and its target's units are kept as `UNRECORDED`.
REFERENCES = "references-2.json"
# In `<root>/rig`: what `Session.reclaim` has moved aside to remove outside the guard.
TRASH = "trash"
# The rig's own share of its volume: after every build its checkouts hold at most this fraction
# of the volume's bytes (`Session.reclaim`), whatever the volume's other users hold.
SHARE = 0.4
# A cargo artifact named for its unit: `<name>-<16 hex digits>`, then an extension or nothing.
HASHED = re.compile(r"-([0-9a-f]{16})(?:\.|$)")
# The target directories of a profile whose entries are units' artifacts (`trim`).
UNIT_DIRECTORIES = ("deps", "build", "examples")
# The unit directories holding the entry of a root unit cargo uplifts (`units_of`).
UPLIFTED_FROM = ("deps", "examples")
# In `REFERENCES`: the units a checkout held before it first recorded a build's, kept as the
# oldest build's until `BUILDS_KEPT` builds of any kind have been recorded since (`left`, the
# count still to come).
UNRECORDED = "unrecorded"
# The cargo commands whose units a build keeps (`Runner._units`).
CARGO_BUILDS = ("build", "check", "clippy", "test", "bench", "rustc")
# How warm a claimed checkout's target is for the run's source, so how long its build takes:
# last installed from that source, from another source (rebuilds what differs), or built from
# nothing (a new checkout).
WARMTH = (SAME, OTHER, COLD) = (0, 1, 2)
# A build's seconds while no build is measured on the host: what a run that has claimed no
# checkout yet owes, and what an entry of another version, which records no price, does.
BUILD_PRIOR_SECONDS = 1200
# The latest builds of each build kept with its measurements.
BUILDS_KEPT = 3
# In a checkout: the commit it last built.
COMMIT = "commit"
GiB = 1 << 30
_HARDWARE: tuple[int | None, int | None] | None = None


def _linux_cgroup_limits() -> tuple[int | None, int | None]:
    """Return `(memory_limit_bytes, cpu_limit_cores)` from Linux cgroup v2/v1 if bounded."""
    mem_limit: int | None = None
    cpu_limit: float | None = None
    try:
        with open("/proc/self/cgroup") as stream:
            lines = stream.read().splitlines()
    except OSError:
        return None, None
    mount = "/sys/fs/cgroup"
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        _, controllers, path = parts
        rel = path.lstrip("/")
        if controllers == "":  # cgroup v2
            cur = os.path.join(mount, rel) if rel else mount
            while True:
                try:
                    with open(os.path.join(cur, "cpu.max")) as f:
                        q, p = f.read().split()
                        if q != "max":
                            val = int(q) / int(p)
                            cpu_limit = val if cpu_limit is None else min(cpu_limit, val)
                except (OSError, ValueError, ZeroDivisionError):
                    pass
                try:
                    with open(os.path.join(cur, "memory.max")) as f:
                        raw = f.read().strip()
                        if raw != "max":
                            val_m = int(raw)
                            mem_limit = val_m if mem_limit is None else min(mem_limit, val_m)
                except (OSError, ValueError):
                    pass
                if os.path.abspath(cur) == os.path.abspath(mount):
                    break
                cur = os.path.dirname(cur)
        else:
            ctrl_set = set(controllers.split(","))
            if "cpu" in ctrl_set:
                for sub in ("cpu,cpuacct", "cpu"):
                    root_c = os.path.join(mount, sub)
                    if not os.path.isdir(root_c):
                        continue
                    cur = os.path.join(root_c, rel) if rel else root_c
                    while True:
                        try:
                            with open(os.path.join(cur, "cpu.cfs_quota_us")) as fq, \
                                 open(os.path.join(cur, "cpu.cfs_period_us")) as fp:
                                q, p = int(fq.read().strip()), int(fp.read().strip())
                                if q > 0 and p > 0:
                                    val = q / p
                                    cpu_limit = val if cpu_limit is None else min(cpu_limit, val)
                        except (OSError, ValueError, ZeroDivisionError):
                            pass
                        if os.path.abspath(cur) == os.path.abspath(root_c):
                            break
                        cur = os.path.dirname(cur)
            if "memory" in ctrl_set:
                root_m = os.path.join(mount, "memory")
                if os.path.isdir(root_m):
                    cur = os.path.join(root_m, rel) if rel else root_m
                    while True:
                        try:
                            with open(os.path.join(cur, "memory.limit_in_bytes")) as fm:
                                val_m = int(fm.read().strip())
                                if 0 < val_m < (1 << 60):
                                    mem_limit = val_m if mem_limit is None else min(mem_limit, val_m)
                        except (OSError, ValueError):
                            pass
                        if os.path.abspath(cur) == os.path.abspath(root_m):
                            break
                        cur = os.path.dirname(cur)
    return mem_limit, (max(1, int(cpu_limit)) if cpu_limit is not None else None)


def _host_hardware() -> tuple[int | None, int | None]:
    """Probe `(memory_bytes, cpu_cores_physical)` on the local host using stdlib only,
    respecting Linux CPU affinity (`os.sched_getaffinity`) and cgroup CPU/RAM limits."""
    global _HARDWARE
    if _HARDWARE is not None:
        return _HARDWARE
    mem_bytes: int | None = None
    phys_cores: int | None = None
    try:
        if sys.platform == "darwin":
            mem_bytes = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=5).strip())
            phys_cores = int(subprocess.check_output(["sysctl", "-n", "hw.physicalcpu"], text=True, timeout=5).strip())
        elif sys.platform.startswith("linux"):
            with open("/proc/meminfo") as stream:
                for line in stream:
                    if line.startswith("MemTotal:"):
                        mem_bytes = int(line.split()[1]) * 1024
                        break
            allowed_cpus = None
            if hasattr(os, "sched_getaffinity"):
                try:
                    allowed_cpus = os.sched_getaffinity(0)
                except OSError:
                    allowed_cpus = None
            cores = set()
            for topo in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/topology"):
                cpu_dir = os.path.basename(os.path.dirname(topo))
                if allowed_cpus is not None and cpu_dir.startswith("cpu"):
                    try:
                        if int(cpu_dir[3:]) not in allowed_cpus:
                            continue
                    except ValueError:
                        continue
                try:
                    with open(os.path.join(topo, "physical_package_id")) as f1, \
                         open(os.path.join(topo, "core_id")) as f2:
                        cores.add((f1.read().strip(), f2.read().strip()))
                except OSError:
                    pass
            if cores:
                phys_cores = len(cores)
            elif allowed_cpus is not None and len(allowed_cpus) > 0:
                phys_cores = len(allowed_cpus)
            else:
                phys_cores = os.cpu_count()
            cg_mem, cg_cpu = _linux_cgroup_limits()
            if cg_mem is not None:
                mem_bytes = min(mem_bytes, cg_mem) if mem_bytes is not None else cg_mem
            if cg_cpu is not None:
                phys_cores = min(phys_cores, cg_cpu) if phys_cores is not None else cg_cpu
        else:
            phys_cores = os.cpu_count()
    except Exception:
        if phys_cores is None:
            phys_cores = os.cpu_count()
    _HARDWARE = (mem_bytes, phys_cores)
    return _HARDWARE


def max_builds(memory_bytes: int | None, cpu_cores_physical: int | None, *, builds: bool = True) -> int:
    """Hardware-derived concurrent build admission cap:
    `min(max(1, (ram - 16GiB) // 24GiB), max(1, phys_cores // 16))`, or 0 when `builds` is False."""
    if not builds:
        return 0
    if memory_bytes is None or cpu_cores_physical is None:
        return 1
    ram_slots = max(1, int((memory_bytes - 16 * GiB) // (24 * GiB)))
    cpu_slots = max(1, int(cpu_cores_physical) // 16)
    return min(ram_slots, cpu_slots)


def cargo_build_jobs(cpu_cores_physical: int | None, limit: int) -> int:
    """Per-build `CARGO_BUILD_JOBS` cap: `max(1, phys_cores // max_builds)`."""
    if cpu_cores_physical is None or limit <= 0:
        return 1
    return max(1, int(cpu_cores_physical) // limit)


def conflicts(a: str, b: str) -> bool:
    if a.startswith(CLAIMED) or b.startswith(CLAIMED):
        return False  # claimed, never requested: the claim takes only a checkout no one holds
    return (a, b) in CONFLICTS or (b, a) in CONFLICTS


def comes_before(entry: dict, mine: str) -> bool:
    """Whether live entry `entry` comes before the waiting request entered as `mine` (its name) in
    the order holds are granted: held, wherever it was entered, or entered before it."""
    return entry["state"] == "held" or entry["entry"] < mine


class FileLock:
    """A non-blocking OS lock on a file; closing it (or exiting) releases it.

    Windows locks a byte range and refuses reads of it, so an entry, whose content is read
    while it is locked, locks a byte far past its content (`offset`); the device lock keeps
    byte 0, where other tools on the host lock it."""

    def __init__(self, path: str, mode: str = "a+b", offset: int = 0):
        self.path = path
        self.offset = offset
        self.file = open(path, mode)  # not inherited by children (PEP 446)

    def try_acquire(self, exclusive: bool = True) -> bool:
        """Whether the lock is now held; False only when another holder has it. Any other
        failure raises."""
        if _WINDOWS:
            import msvcrt

            self.file.seek(self.offset)
            try:
                msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                if error.errno != errno.EACCES:  # what a byte locked by another reports
                    raise
                return False
        else:
            import fcntl

            flag = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
            try:
                fcntl.flock(self.file.fileno(), flag | fcntl.LOCK_NB)
            except BlockingIOError:  # EWOULDBLOCK: another holder has it
                return False
        return True

    def close(self) -> None:
        self.file.close()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Rig:
    """The host's rig directory: entries and the guard serializing every change to them."""

    def __init__(self, root: str, *, max_builds_limit: int | None = None, cpu_cores_physical: int | None = None):
        self.root = root
        self.directory = os.path.join(root, "rig")
        self.entries = os.path.join(self.directory, "entries")
        os.makedirs(self.entries, exist_ok=True)
        mem_bytes, probed_cores = _host_hardware()
        self.cpu_cores_physical = probed_cores if cpu_cores_physical is None else cpu_cores_physical
        self.max_builds = max_builds(mem_bytes, self.cpu_cores_physical) if max_builds_limit is None else max_builds_limit

    def guarded(self, action):
        guard = FileLock(os.path.join(self.directory, "guard.lock"))
        try:
            while not guard.try_acquire():
                time.sleep(0.01)
            return action()
        finally:
            guard.close()

    def live(self) -> list:
        """Live entries in arrival order, removing those whose session is gone. Call guarded."""
        found = []
        for name in sorted(os.listdir(self.entries)):
            if not name.endswith(".json"):
                continue
            path = os.path.join(self.entries, name)
            try:
                probe = FileLock(path, "r+b", ENTRY_LOCK_OFFSET)
            except FileNotFoundError:
                continue  # withdrawn since listed
            try:
                if probe.try_acquire(exclusive=False):
                    probe.close()
                    try:
                        os.remove(path)
                    except FileNotFoundError:
                        pass
                    continue
                probe.file.seek(0)
                # Written whole under the guard: an entry that does not parse is a defect.
                entry = json.loads(probe.file.read().decode())
            finally:
                probe.close()
            entry["entry"] = name
            found.append(entry)
        return found

    def checkout(self, key: str) -> str:
        return os.path.join(self.root, "checkouts", key)

    def run(self, run: str) -> str:
        return os.path.join(self.root, "runs", run)


def account(started: float, waited: dict, now: float) -> tuple[float, float]:
    """A run's seconds since it `started`, as (queued, held): every wait of its session for a
    hold (`waited`: its `WAITED`, the waits ended and when the current one began; empty for a
    run of another version, which records none) and the rest, its work, which its estimate is
    judged against. The one definition of both, for the host's status and the caller's."""
    since = waited.get("since")
    queued = waited.get("waited", 0.0) + (0.0 if since is None else now - since)
    return queued, now - started - queued


def remaining(estimate: float, done: float) -> float:
    """Seconds a run `done` seconds into its work is expected to take still: what its estimate
    leaves; once past it, the estimate says nothing of the end, so as long again as it has taken
    (more than its overrun so far, and growing with it)."""
    return estimate - done if done < estimate else done


class Session:
    def __init__(self, rig: Rig, info: dict):
        self.rig = rig
        self.info = info
        self.entries = {}  # kind -> (path, lock)
        self.held = set()
        self.builds = {}  # checkout kind -> its `Owed` build, until that build ends
        self.claims = {}  # checkout kind -> the tree and build it holds it for, and whether installed
        self.device = None
        self._count = 0
        self._waited, self._since = 0.0, None  # seconds of waits ended; when the current began
        # Told (waited, waiting) at each change to what the session waits for: its runner's events.
        self.on_account = None

        def own():
            directory = rig.run(info["run"])
            os.makedirs(directory, exist_ok=True)
            lock = FileLock(os.path.join(directory, RUN_LOCK))
            if not lock.try_acquire():
                raise OSError("run %s already has a live session" % info["run"])
            return lock

        self.run_lock = rig.guarded(own)  # released when the runner's process ends

    def checkout_fds(self) -> tuple:
        """A step can consume more than one side. Pin exactly the live checkout claims."""
        return tuple(lock.file.fileno() for kind, (_, lock) in self.entries.items()
                     if kind.startswith("checkout:"))

    def built(self, key: str, seconds: float, units) -> dict:
        """Record the build in checkout `key` that took `seconds` and whose cargo steps reference
        `units` (None for a build that ran none): those as its build's references, from when it
        began; the target trimmed to what the kept builds reference (`trim`); its bytes after the
        trim, and what its build added before it (what the build needed room for: into a cold
        checkout, its build's `size`; into one that kept it before, at most its `growth`), with
        the build among its build's `builds`. Only a claim that holds its checkout's build
        records (`Runner` never calls this for a shared one). Its entry owes no build from now."""
        directory = self.rig.checkout(key)
        kind = "checkout:" + key
        build = self.builds[kind].build
        kept = _references(directory)
        before = build in kept
        peak = checkout_bytes(directory)  # outside the guard: a large target takes seconds
        trimmed = {"bytes": 0, "entries": 0}
        installed = self.claims[kind]["installed"]
        if units is not None:
            began = time.time() - seconds
            if not os.path.exists(os.path.join(directory, REFERENCES)):  # what its builds before recorded none of
                # Kept as the oldest build until `BUILDS_KEPT` builds have been recorded (this
                # one the first).
                kept[UNRECORDED] = {"at": 0, "left": BUILDS_KEPT,
                                    "units": sorted(present_units(os.path.join(directory, "target")) - units)}
            if UNRECORDED in kept:
                kept[UNRECORDED]["left"] -= 1
                if kept[UNRECORDED]["left"] == 0:
                    del kept[UNRECORDED]
            kept[build] = {"at": began, "units": sorted(units)}
            kept = dict(sorted(kept.items(), key=lambda item: item[1]["at"])[-BUILDS_KEPT:])
            _write_json(os.path.join(directory, REFERENCES), kept)

        # A checkout may still be building the same tree in another run.
        # Claim the trim under the guard, then walk and remove files outside it.
        def exclusive():
            if len(checkout_entries(self.rig.live())[key]) != 1:
                return False
            self.claims[kind]["installed"] = False
            self._write(kind, "held")
            return True

        budget = int(SHARE * shutil.disk_usage(directory).total / (self.rig.max_builds + 1))
        excess = max(0, peak - budget)
        if self.rig.guarded(exclusive):
            trimmed = trim(os.path.join(directory, "target"), kept if units is not None else None, excess)
        after = peak - trimmed["bytes"]  # `trim` counts what it removes as `checkout_bytes` does

        def record():
            self.claims[kind]["installed"] = installed
            pending = self.builds.pop(kind)
            added = peak - _recorded(os.path.join(directory, "size"))
            _record(os.path.join(directory, "size"), after)
            measured = _measured(self.rig.directory, pending.build)
            if pending.warmth == COLD:
                measured["size"] = added
            elif before:
                measured["growth"] = max(added, measured.get("growth", 0))
            measured["builds"] = [*measured.get("builds", []), {
                "seconds": round(seconds),
                "from": None if pending.warmth == COLD else _read(os.path.join(directory, COMMIT)),
                "to": pending.commit, "built": before,
            }][-BUILDS_KEPT:]
            os.makedirs(os.path.join(self.rig.directory, MEASURED), exist_ok=True)
            _write_json(_measured_path(self.rig.directory, pending.build), measured)
            with open(os.path.join(directory, COMMIT), "w") as stream:
                stream.write(pending.commit)
            self._write(kind, "held")
            return {"bytes": after, "added_bytes": added, "trimmed": trimmed}

        return self.rig.guarded(record)

    def shared_built(self, key: str) -> None:
        """Mark the end of the build of shared checkout `key`, which its holder records (`built`):
        its entry's change is when this run's build ended."""
        self.rig.guarded(lambda: self._write("checkout:" + key, "held"))

    def _write(self, kind: str, state: str) -> None:
        path, lock = self.entries[kind]
        entry = dict(self.info, kind=kind, state=state, changed=_now(), **self.claims.get(kind, {}))
        if kind in self.builds:
            pending = self.builds[kind]
            entry["build"], entry["need"], entry["seconds"] = pending.warmth, pending.need, pending.seconds
        lock.file.seek(0)
        lock.file.truncate()
        lock.file.write(json.dumps(entry).encode())
        lock.file.flush()

    def _account(self, blocked: bool = False) -> None:
        """Record in the run's directory (`WAITED`) how long the session has waited, for an
        entry it does not hold yet or, `blocked`, to enter its first: the seconds of waits ended
        (`waited`) and when the current one began (`since`, None while it waits for nothing), so
        `status` counts only its work as its progress. Call guarded, after every change to what
        it waits for."""
        waiting = blocked or any(kind not in self.held for kind in self.entries)
        if waiting == (self._since is not None):
            return
        now = time.time()
        if waiting:
            self._since = now
        else:
            self._waited, self._since = self._waited + now - self._since, None
        _write_json(os.path.join(self.rig.run(self.info["run"]), WAITED), {"waited": self._waited, "since": self._since})
        if self.on_account is not None:
            self.on_account(self._waited, self._since is not None)

    def _others(self, live: list) -> list:
        """Live runs of another protocol, which keep this session's first entry out."""
        others = [e for e in live if e.get("protocol") != PROTOCOL]
        return others if not self.entries else []

    def _enter(self, live: list, kind: str, state: str, offset: int = 0) -> None:
        """A new entry for `kind`, after every live one. Call guarded."""
        sequence = 1 + offset + max((int(e["entry"].split("-")[0]) for e in live), default=0)
        self._count += 1
        name = "%012d-%d-%d.json" % (sequence, os.getpid(), self._count)
        path = os.path.join(self.rig.entries, name)
        lock = FileLock(path, "w+b", ENTRY_LOCK_OFFSET)
        if not lock.try_acquire():  # a new file under the guard: nothing else can hold it
            raise OSError("cannot lock the new entry %s" % path)
        self.entries[kind] = (path, lock)
        self._write(kind, state)

    def request(self, kind: str) -> list:
        """Enter a request for `kind`; nothing, or, for the session's first request while a
        run of another protocol is live, those runs' entries, entering none (see
        `blocking`)."""

        def enter():
            live = self.rig.live()
            others = self._others(live)
            if not others:
                self._enter(live, kind, "waiting")
            self._account(blocked=bool(others))
            return others

        return self.rig.guarded(enter)

    def claim(self, source: str, tree: str, build: str, fallback: int, commit: str, seconds: float):
        """Claim one checkout: its name and shared flag or the runs of another protocol blocking it."""
        claims, others = self.claim_group([dict(source=source, tree=tree, build=build, fallback=fallback,
                                                commit=commit, seconds=seconds)])
        return (*claims[0], []) if claims else (None, False, others)

    def claim_group(self, ops):
        """Reserve every uncached side together. Reprice under the guard: claims,
        measurements and disk space can change between placement and reservation.
        On a protocol conflict reserve nothing and return the blocking entries."""
        base = os.path.join(self.rig.root, "checkouts")

        def take():
            live = self.rig.live()
            others = self._others(live)
            if others:
                self._account(blocked=True)
                return [], others
            own = {kind.split(":", 1)[1] for kind in self.held if kind.startswith("checkout:")}
            sides = [(op["source"], op["tree"], op["build"]) for op in ops]
            names = set(_directories(base))
            free = names - held_checkouts(live)
            shares, choices = checkout_choices(self.rig.root, live, own, free, sides)
            fallbacks = {op["build"]: op["fallback"] for op in ops}
            measured = {key: _measured(self.rig.directory, key) for key in fallbacks}
            budget = room(self.rig.root, live, run_times(self.rig, live), free, own, self.info["run"])
            selected = choose(choices, measured, fallbacks, budget)
            claims = []
            for op, share, (slot, growth) in zip(ops, shares, selected):
                if share or slot:
                    name = (share or slot)["name"]
                else:
                    name = next("slot-%d" % n for n in range(len(names) + 1) if "slot-%d" % n not in names)
                    names.add(name)
                directory = os.path.join(base, name)
                os.makedirs(directory, exist_ok=True)
                kind = "checkout:" + name
                self.claims[kind] = {"tree": op["tree"], "key": op["build"], "installed": share is not None}
                if share is None:  # a sharer owes no build: its holder records and trims the checkout
                    fallback = op["fallback"]
                    self.builds[kind] = Owed(slot["warmth"] if slot else COLD, op["build"], fallback,
                                             fallback if growth is None else growth, op["commit"], op["seconds"])
                self._enter(live, kind, "held", offset=len(claims))
                self.held.add(kind)
                with open(os.path.join(directory, "used"), "w") as stream:
                    stream.write(_now())
                if share is None:  # its source is about to change: it holds no tree until installed
                    with open(os.path.join(directory, SOURCE), "w") as stream:
                        stream.write(op["source"])
                    _clear(os.path.join(directory, TREE))
                claims.append((name, share is not None))
            self._account()
            return claims, []

        return self.rig.guarded(take)

    def try_hold_cached_output(self, key: str, required: list | tuple = ()) -> bool:
        """Atomically verify that `<root>/outputs/<key>` is a complete, verified build output
        satisfying `required` (relative paths under `target/` that must exist and be proven) and
        acquire the `output:<key>` lease under the SAME `guard.lock` so concurrent reclaim/evict
        cannot discard it between lookup and lease acquisition. Updates `OUTPUT_USED` on hit."""
        kind = "output:" + key

        def take():
            output = os.path.join(self.rig.root, OUTPUTS, key)
            if not _output_verified(output, required):
                return False
            if kind not in self.entries:
                live = self.rig.live()
                if self._others(live):
                    return False
                self._enter(live, kind, "held")
                self.held.add(kind)
            with open(os.path.join(output, OUTPUT_USED), "w") as stream:
                stream.write(_now())
            return True

        return self.rig.guarded(take)

    def hold_output(self, key: str, required: list | tuple = ()) -> None:
        """Hold the build output `key` (another live run of its tree and build may hold it too).
        One no live run holds that is incomplete or fails `_output_verified(output, required)`
        (e.g. left by a dead run or missing a required executable) is retired under `guard.lock`
        before the lease is taken; live-held outputs are never discarded here."""

        kind = "output:" + key
        if kind in self.entries:  # its other side builds the same tree the same way
            return
        trash = os.path.join(self.rig.directory, TRASH)

        def take():
            live, output = self.rig.live(), os.path.join(self.rig.root, OUTPUTS, key)
            if os.path.isdir(output) and kind not in {e["kind"] for e in live}:
                if required:
                    valid = _output_verified(output, required)
                else:
                    done = os.path.exists(os.path.join(output, OUTPUT_DONE))
                    prov = os.path.join(output, OUTPUT_PROVENANCE)
                    valid = done and (not os.path.exists(prov) or _output_verified(output))
                if not valid:
                    _discard_output(self.rig.root, trash, key)
            self._enter(live, kind, "held")
            self.held.add(kind)
            os.makedirs(output, exist_ok=True)

        self.rig.guarded(take)
        for name in _directories(trash):
            _remove_tree(os.path.join(trash, name))

    def _reclaim_outputs(self) -> tuple[list, int]:
        """Discard any unheld incomplete/unverified outputs immediately, then evict the oldest
        unheld verified outputs (by `OUTPUT_USED` / `OUTPUT_DONE` mtime) until retained outputs
        fit within the disk-aware LRU budget (`min(OUTPUT_CACHE_MAX_BYTES, OUTPUT_CACHE_SHARE *
        volume_total)`) and the volume keeps `SYSTEM_FLOOR` free. Returns `(removed_keys, freed_bytes)`."""
        root = self.rig.root
        trash = os.path.join(self.rig.directory, TRASH)
        removed, freed = [], 0

        def discard_incomplete():
            live = self.rig.live()
            dropped = []
            for key in _unheld_outputs(root, live):
                if not _output_verified(os.path.join(root, OUTPUTS, key)):
                    if _discard_output(root, trash, key):
                        dropped.append(key)
            return dropped

        removed.extend(self.rig.guarded(discard_incomplete))
        for name in _directories(trash):
            _remove_tree(os.path.join(trash, name))

        budget = min(OUTPUT_CACHE_MAX_BYTES, int(OUTPUT_CACHE_SHARE * shutil.disk_usage(root).total))
        outputs_root = os.path.join(root, OUTPUTS)
        sizes = {key: _held_bytes(os.path.join(outputs_root, key)) for key in _directories(outputs_root)}

        def evict_one_output():
            live = self.rig.live()
            unheld = _unheld_outputs(root, live)
            if not unheld:
                return None
            all_outputs = _directories(outputs_root)
            total_bytes = sum(
                sizes[k] if k in sizes else _held_bytes(os.path.join(outputs_root, k))
                for k in all_outputs
            )
            if total_bytes <= budget and room_free(root) >= 0:
                return None
            oldest = min(unheld, key=lambda k: (_output_used_mtime(os.path.join(outputs_root, k)), k))
            if _discard_output(root, trash, oldest):
                return oldest
            return None

        while True:
            evicted = self.rig.guarded(evict_one_output)
            if evicted is None:
                break
            freed += sizes.pop(evicted, 0)
            removed.append(evicted)
            for name in _directories(trash):
                _remove_tree(os.path.join(trash, name))
        return removed, freed

    def end_outputs(self) -> list:
        """Release every output the session holds. Incomplete/unverified outputs with no other
        live holder are discarded immediately; completed verified outputs are retained in the
        bounded disk-aware LRU cache (`_reclaim_outputs`). Returns the output keys removed."""
        trash = os.path.join(self.rig.directory, TRASH)
        removed = []
        for kind in [kind for kind in self.entries if kind.startswith("output:")]:
            key = kind.split(":", 1)[1]

            def release_and_maybe_discard():
                self._withdraw(kind)
                if kind in {e["kind"] for e in self.rig.live()}:
                    return False
                output = os.path.join(self.rig.root, OUTPUTS, key)
                if _output_verified(output):
                    return False
                return _discard_output(self.rig.root, trash, key)

            if self.rig.guarded(release_and_maybe_discard):
                removed.append(key)
        for name in _directories(trash):
            _remove_tree(os.path.join(trash, name))
        lru_removed, _ = self._reclaim_outputs()
        for key in lru_removed:
            if key not in removed:
                removed.append(key)
        return removed

    def installed(self, name: str) -> None:
        """Record that checkout `name` holds the tree it was claimed for, which runs of that tree
        and build may share from now."""
        kind = "checkout:" + name

        def mark():
            self.claims[kind]["installed"] = True
            with open(os.path.join(self.rig.checkout(name), TREE), "w") as stream:
                stream.write(self.claims[kind]["tree"])
            self._write(kind, "held")

        self.rig.guarded(mark)

    def blocking(self, kind: str) -> list:
        """Entries that keep `kind` from being held now; empty once it is held."""

        def judge():
            mine = os.path.basename(self.entries[kind][0])
            live = self.rig.live()
            # A run of another protocol that came after this one waits on it.
            blockers = [entry for entry in live
                        if entry["run"] != self.info["run"] and entry.get("protocol") == PROTOCOL
                        and conflicts(entry["kind"], kind) and comes_before(entry, mine)]
            if blockers:
                return blockers
            if kind == "build":
                limit = self.rig.max_builds
                if limit <= 0:
                    return [{"kind": "build", "who": "host disables builds (max_builds=0)",
                             "run": None, "state": "held"}]
                ahead_builds = [entry for entry in live
                                if entry["run"] != self.info["run"] and entry.get("protocol") == PROTOCOL
                                and entry["kind"] == "build" and comes_before(entry, mine)]
                if len(ahead_builds) >= limit:
                    return ahead_builds
            if kind in DEVICE_KINDS and self.device is None:
                device = FileLock(os.path.join(self.rig.root, "lock"))
                if not device.try_acquire():
                    device.close()
                    return [{"kind": "device", "who": "a tool holding %s" % device.path,
                             "run": None, "state": "held"}]
                self.device = device
            self._write(kind, "held")
            self.held.add(kind)
            self._account()
            return []

        return self.rig.guarded(judge)

    def _withdraw(self, kind: str) -> None:
        entry = self.entries.pop(kind, None)
        if entry is None:
            return
        path, lock = entry
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
        lock.close()
        self.held.discard(kind)
        self._account()
        if self.device is not None and not self.held.intersection(DEVICE_KINDS):
            self.device.close()
            self.device = None

    def release(self, kind: str) -> None:
        self.rig.guarded(lambda: self._withdraw(kind))

    def release_all(self) -> None:
        for kind in list(self.entries):
            self.release(kind)

    def evict(self, keep: str) -> dict:
        base = os.path.join(self.rig.root, "checkouts")
        trash = os.path.join(self.rig.directory, TRASH)
        # Each building checkout's bytes, measured outside the guard as `built` measures them
        # (a large target takes seconds, and every hold and status waits on the guard); under
        # it, only which checkouts are held is read again, and one held meanwhile is measured.
        # Evicted directories are moved into `trash` under the guard and removed outside it,
        # re-checking `room_free` after each removal so `guard.lock` is never held across rmtree.
        sizes = {}
        removed = []
        before = room_free(self.rig.root)

        # An uninstalled owner obtained an unheld slot and cannot acquire
        # sharers until installed(). A failed build never reached built(),
        # so reclaim its abandoned sessions before deciding what else must
        # go. Count the remaining bytes as the starting size, not progress
        # made by the incoming build. Reuse this walk in the room check.
        kind = "checkout:" + keep
        checkout = os.path.join(base, keep)
        target = os.path.join(checkout, "target")
        if kind in self.builds and not self.claims[kind]["installed"] and os.path.isdir(target):
            _trim_incremental(target, 0)
            sizes[keep] = checkout_bytes(checkout)
            _record(os.path.join(checkout, "size"), sizes[keep])

        def step():
            live = self.rig.live()
            held = held_checkouts(live)
            if (held | {keep}) - set(sizes):
                return ("measure", None)
            free = room_free(self.rig.root)
            fallback = largest(self.rig.directory)
            entries = checkout_entries(live)

            def growth(key):  # what checkout `key` may still add: the most any of its holders owes
                bound = max(owed(entry, fallback) for entry in entries[key])
                return bound - min(bound, max(0, sizes[key] - _recorded(os.path.join(base, key, "size"))))

            # This run's checkouts, and the other runs', but those only runs waiting for room after
            # it hold. A checkout comes free once every run holding it has ended, so one a run
            # waiting after it also holds never counts as coming free: that run waits for it.
            later = _waiting_after(live, self.entries.get("room"))
            holders = {key: {entry["run"] for entry in held} for key, held in entries.items()}
            mine = {key for key, runs in holders.items() if self.info["run"] in runs}
            own = {key for key in mine if "checkout:" + key in self.builds}  # those it builds, not shares
            building = {key for key, runs in holders.items() if key not in mine and not runs <= later}
            others = {key: runs for key, runs in holders.items() if key in building and not runs & later}
            needed = sum(growth(key) for key in mine | building)
            if free < needed:
                moved = _move_least_recent(self.rig.root, live, trash, {keep})
                if moved is not None:
                    return ("moved", moved)
            return ("done", {
                "removed": removed,
                "free_bytes": free,
                "freed_bytes": free - before,
                "needed_bytes": needed,
                "own_bytes": sum(growth(key) for key in own),
                "releasable_bytes": sum(sizes[key] for key in others),
                "releasing": sorted(set().union(*others.values())),
            })

        for name in _directories(trash):
            _remove_tree(os.path.join(trash, name))
        while True:
            for key in (self.rig.guarded(lambda: held_checkouts(self.rig.live())) | {keep}) - set(sizes):
                sizes[key] = checkout_bytes(os.path.join(base, key))
            status, payload = self.rig.guarded(step)
            if status == "done":
                return payload
            if status == "moved":
                kind, name, aside = payload
                _remove_tree(aside)
                removed.append("%s/%s" % (kind, name))

    def reclaim(self) -> dict:
        """After a build: remove the checkouts no live run holds, least recently used first,
        until the rig's checkouts hold no more than its `SHARE` of the volume, never waiting (what
        is left may all be held): the checkouts removed and the bytes they held. What the
        volume's other users hold never makes the rig remove a warm checkout here; only a build
        short of room does (`evict`). Each is moved aside under the guard and removed outside it,
        so a large one keeps no other run's holds waiting."""
        root = self.rig.root
        base, trash = os.path.join(root, "checkouts"), os.path.join(self.rig.directory, TRASH)
        budget = SHARE * shutil.disk_usage(root).total
        sizes = {name: _held_bytes(os.path.join(base, name)) for name in _directories(base)}
        removed, freed = [], 0

        output_removed, output_freed = self._reclaim_outputs()
        removed += ["%s/%s" % (OUTPUTS, key) for key in output_removed]
        freed += output_freed
        max_checkouts = self.rig.max_builds + 1

        def evict_one():
            live = self.rig.live()
            current = _directories(base)
            # Re-evaluate both total bytes and checkout count under the guard so concurrent
            # reclaimers cannot race and discard warm checkouts past `max_checkouts`.
            total_bytes = sum(
                sizes[name] if name in sizes else _held_bytes(os.path.join(base, name))
                for name in current
            )
            if total_bytes <= budget and len(current) <= max_checkouts:
                return None
            return _move_least_recent(root, live, trash, checkouts_only=True)

        while True:
            for name in _directories(trash):  # moved aside, by this reclaim or one that did not finish
                _remove_tree(os.path.join(trash, name))
            moved = self.rig.guarded(evict_one)
            if moved is None:
                break
            _, name, aside = moved
            # One made since `sizes` was taken is measured where it was moved.
            freed += sizes.pop(name) if name in sizes else checkout_bytes(aside)
            removed.append("checkouts/" + name)
        return {"removed": removed, "freed_bytes": freed}


def _output_used_mtime(output_dir: str) -> float:
    used = _mtime(os.path.join(output_dir, OUTPUT_USED))
    return used if used > 0 else _mtime(os.path.join(output_dir, OUTPUT_DONE))


def _output_verified(output_dir: str, required: list | tuple = ()) -> bool:
    """Whether `output_dir` is a complete, verified build output (`src/`, `OUTPUT_DONE`, `TESTS`,
    and `OUTPUT_PROVENANCE` with verified status) containing every `required` relative executable
    under `target/` (and having each required executable backed by provenance)."""
    if not os.path.isdir(os.path.join(output_dir, "src")):
        return False
    if not os.path.exists(os.path.join(output_dir, OUTPUT_DONE)):
        return False
    if not os.path.exists(os.path.join(output_dir, TESTS)):
        return False
    prov_path = os.path.join(output_dir, OUTPUT_PROVENANCE)
    try:
        with open(prov_path) as stream:
            proof = json.load(stream)
    except (OSError, ValueError):
        return False
    if not isinstance(proof, dict):
        return False
    status = proof.get("status")
    if required:
        if status != "verified":
            return False
        kept = [p.replace("\\", "/") for p in proof.get("kept", []) if isinstance(p, str)]
        verified_exes = [
            e["path"].replace("\\", "/")
            for e in proof.get("executables", [])
            if isinstance(e, dict) and e.get("status") == "verified" and isinstance(e.get("path"), str)
        ]
        proven = kept + verified_exes
        for rel in required:
            norm = rel.replace("\\", "/").lstrip("/")
            if not os.path.isfile(os.path.join(output_dir, "target", norm)):
                return False
            suffix = "/" + norm
            if not any(p.endswith(suffix) or p == norm for p in proven):
                return False
    elif status not in ("verified", "no-built-executable"):
        return False
    return True


def _discard_output(root: str, trash: str, key: str) -> bool:
    """Move build output `key` into `trash`, removed from there outside the guard. Call guarded.
    Returns whether the output directory existed and was moved."""
    source = os.path.join(root, OUTPUTS, key)
    if not os.path.exists(source):
        return False
    os.makedirs(trash, exist_ok=True)
    os.rename(source, os.path.join(trash, "output-%s-%d-%d" % (key, os.getpid(), time.time_ns())))
    return True


def _link_tree(origin: str, destination: str) -> None:
    """`destination` as `origin`'s tree: its directories made, its files linked, its links kept."""
    for current, directories, files in os.walk(origin):
        into = os.path.join(destination, os.path.relpath(current, origin))
        os.makedirs(into, exist_ok=True)
        for name in files + [d for d in directories if os.path.islink(os.path.join(current, d))]:
            path = os.path.join(current, name)
            if os.path.islink(path):
                os.symlink(os.readlink(path), os.path.join(into, name))
            else:
                os.link(path, os.path.join(into, name))
        directories[:] = [d for d in directories if not os.path.islink(os.path.join(current, d))]


def _held_bytes(checkout: str) -> int:
    """The bytes checkout `checkout` holds: as its last build recorded them (`size`, a recorded 0
    among them), else, for one no build recorded, measured now (never recorded here: a run
    building in it measures what its build adds against its own record)."""
    size = os.path.join(checkout, "size")
    return _recorded(size) if os.path.exists(size) else checkout_bytes(checkout)


def _remove_tree(path: str) -> None:
    """Remove the directory at `path` and what it holds. An entry gone meanwhile (another
    remover's) is no failure; any other failure raises, so nothing counts as removed that is not."""

    def gone(function, at, error):
        error = error if isinstance(error, BaseException) else error[1]
        if not isinstance(error, FileNotFoundError):
            raise error

    shutil.rmtree(path, **({"onexc": gone} if sys.version_info >= (3, 12) else {"onerror": gone}))


def _least_recent(root: str, live: list, keep: set) -> list:
    """What a run whose checkouts are `keep` may evict, the one owner of it (its eviction,
    `_move_least_recent`, and the room placement counts it to find, `room`): the checkouts
    no live run holds, but its own, the unheld cached outputs, and the directories of gone runs,
    never an ended one not yet fetched, least recently used first: each as `(kind, name)`. Call guarded."""
    base, runs, outputs_dir = os.path.join(root, "checkouts"), os.path.join(root, "runs"), os.path.join(root, OUTPUTS)
    held, running = held_checkouts(live), {e["run"] for e in live}
    unheld_outputs = _unheld_outputs(root, live)
    candidates = [
        (_mtime(os.path.join(base, key, "used")), "checkouts", key)
        for key in _directories(base) if key not in held and key not in keep
    ] + [
        (_output_used_mtime(os.path.join(outputs_dir, key)), OUTPUTS, key)
        for key in unheld_outputs
    ] + [
        (_mtime(os.path.join(runs, run)), "runs", run)
        for run in _directories(runs) if run not in running
    ]
    found = []
    for _, kind, name in sorted(candidates):
        directory = os.path.join(root, kind, name)
        if kind == "runs" and (_owned(directory) or _owned(directory, STAGE_LOCK)
                               or os.path.exists(os.path.join(directory, ENDED))):
            continue  # a live run's, one its caller is staging, or an ended one not fetched
        found.append((kind, name))
    return found


def _unheld_outputs(root: str, live: list) -> list:
    """The build outputs no live run holds: left by a run that died without removing its own
    (`reclaim` removes them after every build)."""
    held = {e["kind"].split(":", 1)[1] for e in live if e["kind"].startswith("output:")}
    return [key for key in _directories(os.path.join(root, OUTPUTS)) if key not in held]


def _move_least_recent(root: str, live: list, trash: str, keep: set | None = None, *, checkouts_only: bool = False):
    """Move the least recently used evictable entry (`_least_recent`) into `trash` (no run takes
    it from there): `(kind, name, aside)`, or None when there is none. Call guarded."""
    for kind, name in _least_recent(root, live, keep or set()):
        if checkouts_only and kind != "checkouts":
            continue
        os.makedirs(trash, exist_ok=True)
        aside = os.path.join(trash, "%s-%s-%d-%d" % (kind, name, os.getpid(), time.time_ns()))
        os.rename(os.path.join(root, kind, name), aside)
        return kind, name, aside
    return None


def _waiting_after(live: list, room) -> set:
    """The runs waiting for room after the `room` request entry (its path; None: after none,
    as one not waiting is after every run that is)."""
    if room is None:
        return set()
    mine = os.path.basename(room[0])
    return {e["run"] for e in live if e["kind"] == "room" and e["entry"] > mine}


def held_checkouts(live: list) -> set:
    return {e["kind"].split(":", 1)[1] for e in live if e["kind"].startswith("checkout:")}


def checkout_entries(live: list) -> dict:
    """Each held checkout's entries, one for each run holding it (several share one tree)."""
    found = {}
    for entry in live:
        if entry["kind"].startswith("checkout:"):
            found.setdefault(entry["kind"].split(":", 1)[1], []).append(entry)
    return found


def shareable(live: list, own: set, tree: str, build: str):
    """The checkout live runs hold for tree `tree` and build `build` and have installed it in,
    which a run of the same tree and build shares, but one in `own` (those the run's earlier
    sides hold) or one a run of another protocol holds; None when there is none."""
    for name, entries in sorted(checkout_entries(live).items()):
        if name not in own and all(entry.get("protocol") == PROTOCOL and entry.get("tree") == tree
                                   and entry.get("key") == build and entry.get("installed") for entry in entries):
            return name
    return None


def _names(directory: str) -> list:
    return os.listdir(directory) if os.path.isdir(directory) else []


def _directories(base: str) -> list:
    return [name for name in _names(base) if os.path.isdir(os.path.join(base, name))]


def _waited(rig: Rig, run: str) -> dict:
    """Run `run`'s `WAITED`; empty until it first waits."""
    try:
        with open(os.path.join(rig.run(run), WAITED)) as stream:
            return json.load(stream)
    except FileNotFoundError:
        return {}


def _read(path: str):
    try:
        with open(path) as stream:
            return stream.read()
    except FileNotFoundError:
        return None


def checkout_info(base, name, source, tree, build, *, shared=False):
    directory = os.path.join(base, name)
    recorded = _read(os.path.join(directory, SOURCE))
    return {
        "name": name, "source": recorded, "size": _recorded(os.path.join(directory, "size")),
        "warmth": SAME if shared or recorded == source else OTHER,
        "same_tree": shared or _read(os.path.join(directory, TREE)) == tree,
        "commit": _read(os.path.join(directory, COMMIT)),
        "built": build in _references(directory), "shared": shared,
    }


def ranked(base, free, source, tree, build):
    """Free checkouts in reuse order, before accounting for the cost of keeping one."""
    def rank(slot):
        directory = os.path.join(base, slot["name"])
        return (slot["built"], slot["same_tree"], slot["warmth"] == SAME,
                _mtime(os.path.join(directory, SOURCE)), _mtime(os.path.join(directory, "used")), slot["name"])

    return sorted((checkout_info(base, name, source, tree, build) for name in free), key=rank, reverse=True)


def checkout_choices(root, live, own, free, sides):
    """Verified outputs and installed shares are fixed. All other sides
    compete for the same free slots and the same growth budget."""
    base = os.path.join(root, "checkouts")
    checkouts, choices = [], []
    for entry_side in sides:
        source, tree, build = entry_side[:3]
        output = entry_side[3] if len(entry_side) >= 4 else None
        required = entry_side[4] if len(entry_side) >= 5 else ()
        unless = entry_side[5] if len(entry_side) >= 6 else None
        if ((unless and os.path.exists(unless)) or
                (output and _output_verified(os.path.join(root, OUTPUTS, output), required))):
            checkouts.append({
                "name": None, "source": source, "size": 0, "warmth": SAME,
                "same_tree": True, "commit": None, "built": True, "shared": False,
                "cached": True, "output": output,
            })
            choices.append(None)
            continue
        shared = shareable(live, own, tree, build)
        if shared is not None:
            own.add(shared)
            checkouts.append(checkout_info(base, shared, source, tree, build, shared=True))
            choices.append(None)
        else:
            checkouts.append(None)
            choices.append((build, ranked(base, free, source, tree, build)))
    return checkouts, choices


def choose(choices, measured, fallbacks, room):
    """First feasible assignment in reuse order. Keeping a slot costs its
    recorded bytes plus warm growth; a new slot costs the full cold size.
    Never strand a sibling by reserving its space or its only fitting slot."""
    options = []
    for item in choices:
        if item is None:
            options.append([(None, 0, 0)])
            continue
        build, slots = item
        record = measured[build]
        cold = record.get("size")
        row = []
        for slot in [*slots, None]:
            need = record.get("growth", cold) if slot and slot["built"] else cold
            cost = (slot["size"] if slot else 0) + (fallbacks[build] if need is None else need)
            row.append((slot, need, cost))
        options.append(row)

    # Bound the search by the cheapest possible remaining sides, even
    # before excluding overlapping slots. The common single side is linear.
    minimum = [0] * (len(options) + 1)
    for i in reversed(range(len(options))):
        minimum[i] = minimum[i + 1] + min(cost for _, _, cost in options[i])

    def fit(index, taken, budget):
        if budget < minimum[index]:
            return None
        if index == len(options):
            return []
        for slot, need, cost in options[index]:
            if slot and slot["name"] in taken:
                continue
            rest = fit(index + 1, taken | {slot["name"]} if slot else taken, budget - cost)
            if rest is not None:
                return [(slot, need), *rest]
        return None

    for _, budget in room_budgets(room):
        selected = fit(0, set(), budget)
        if selected is not None:
            return selected
    # No assignment fits even after every other run ends. Preserve reuse
    # order for the refusal diagnostic; the host rechecks actual space.
    return fit(0, set(), float("inf"))


def room_budgets(room):
    """Net space now and after each group of simultaneous lease expirations."""
    budget = room["available"] - room["owed"]
    yield 0.0, budget
    ending = room["ending"]
    for index, (ends, freed, debt) in enumerate(ending):
        budget += freed + debt
        if index + 1 == len(ending) or ending[index + 1][0] != ends:
            yield ends, budget


def price_checkouts(status, fallbacks):
    """Replay a guarded snapshot when peer measurements replace local
    estimates. A reported need stays None until measured on this host."""
    if "choices" not in status:
        return
    available, choices = status["choices"]
    room = status["room"]
    room["available"] = available
    selected = choose(choices, status["measured"], fallbacks, room)
    for i, (slot, growth) in enumerate(selected):
        if choices[i] is not None:
            status["checkouts"][i], status["needs"][i] = slot, growth
            if slot is not None:
                room["available"] -= slot["size"]


def _mtime(path: str) -> float:
    try:
        return os.path.getmtime(path)
    except FileNotFoundError:
        return 0.0


def _owned(run: str, lock: str = RUN_LOCK) -> bool:
    """Whether a live process holds this run directory's `lock`: its runner's (`RUN_LOCK`), or
    `start`'s while its caller stages it (`STAGE_LOCK`). Call guarded."""
    try:
        probe = FileLock(os.path.join(run, lock), "r+b")
    except FileNotFoundError:
        return False
    try:
        return not probe.try_acquire()
    finally:
        probe.close()


class Owed:
    """A claimed checkout's build, until it ends: its warmth, its build (`engine.build_key`), the
    claim's fallback, the bytes it may add (`need`), the commit it builds, the seconds its
    caller priced it at. A claim that shares its checkout owes none: its holders' build is
    the checkout's."""

    def __init__(self, warmth: int, build: str, fallback: int, need: int, commit: str, seconds: float):
        self.warmth, self.build, self.fallback, self.need = warmth, build, fallback, need
        self.commit, self.seconds = commit, seconds


MEASURED = "builds"  # in `<root>/rig`: each build's measurements, `<build>.json`


def _measured_path(directory: str, build: str) -> str:
    return os.path.join(directory, MEASURED, build + ".json")


def _measured(directory: str, build: str) -> dict:
    """What builds of `build` measured on the host whose rig directory is `directory`: its
    `size` and its `growth`, each once measured (see the module documentation); none while no
    build of it was. Written whole (`_write_json`), so a record that does not read is a fault."""
    try:
        with open(_measured_path(directory, build)) as stream:
            return json.load(stream)
    except FileNotFoundError:
        return {}


def slowest(directory: str) -> float:
    """The slowest build measured on the host, `BUILD_PRIOR_SECONDS` while none is."""
    found = os.path.join(directory, MEASURED)
    names = os.listdir(found) if os.path.isdir(found) else []
    return max((build["seconds"] for name in names if name.endswith(".json")
                for build in _measured(directory, name[:-len(".json")]).get("builds", [])),
               default=BUILD_PRIOR_SECONDS)


def largest(directory: str) -> int:
    """The largest build `size` measured on the host, 0 when none is."""
    found = os.path.join(directory, MEASURED)
    names = os.listdir(found) if os.path.isdir(found) else []
    return max((_measured(directory, name[:-len(".json")]).get("size", 0)
                for name in names if name.endswith(".json")), default=0)


def _references(checkout: str) -> dict:
    """The builds checkout `checkout` keeps, each with the units its latest build referenced
    and when (`REFERENCES`); written whole, so a record that does not read is a fault."""
    try:
        with open(os.path.join(checkout, REFERENCES)) as stream:
            return json.load(stream)
    except FileNotFoundError:
        return {}


def units_of(target: str, paths) -> set:
    """The units of `target` the artifact paths `paths` name: `<profile>/<dir>/<hash>` for each
    under a profile's unit directory (`UNIT_DIRECTORIES`) whose entry there is hashed, and for
    each artifact of a root unit cargo uplifted (an executable or library it put unhashed in
    its profile or `examples/`, a hard link or a copy of the unit's own entry, and the only
    path it reports for it), the unit of each hashed entry of that name with its contents;
    paths elsewhere (another target, a profile's own output no unit's entry matches) name
    none. Cargo's symlink of an uplifted executable's debug bundle names no more than the
    executable."""
    units = set()
    listed = {}  # profile, relative to `target` -> the (directory, name) of each entry it may uplift
    for path in paths:
        parts = os.path.relpath(path, target).split(os.sep)
        if parts[0] == os.pardir:
            continue
        under = next((index for index, part in enumerate(parts[:-1]) if part in UNIT_DIRECTORIES), None)
        found = HASHED.search(parts[under + 1]) if under is not None else None
        if found:
            units.add("/".join(parts[:under + 1] + [found.group(1)]))
            continue
        profile = parts[:-2] if len(parts) > 2 and parts[-2] in UNIT_DIRECTORIES else parts[:-1]
        if not profile or not stat.S_ISREG(os.lstat(path).st_mode):  # cargo reports what its step produced
            continue
        relative = "/".join(profile)
        if relative not in listed:
            listed[relative] = [(directory, name) for directory in UPLIFTED_FROM
                                for name in _names(os.path.join(target, *profile, directory))]
        stem, dot, suffix = parts[-1].partition(".")  # its unit's entry: `<crate name>-<hash>`, then the suffix
        entry = re.compile("%s-([0-9a-f]{16})%s\\Z" % ("[-_]".join(re.escape(word) for word in re.split("[-_]", stem)),
                                                       re.escape(dot + suffix)))
        for directory, name in listed[relative]:
            found = entry.match(name)
            if found and filecmp.cmp(path, os.path.join(target, *profile, directory, name), shallow=False):
                units.add("%s/%s/%s" % (relative, directory, found.group(1)))
    return units


def _unit_directories(target: str) -> list:
    """Each profile's unit directories (`<profile>/<dir>`, and under a target triple
    `<triple>/<profile>/<dir>`), relative to `target`."""
    found = []
    for first in _directories(target):
        for second in _directories(os.path.join(target, first)):
            if second in UNIT_DIRECTORIES:
                found.append(first + "/" + second)
                continue
            found += ["%s/%s/%s" % (first, second, third)
                      for third in _directories(os.path.join(target, first, second)) if third in UNIT_DIRECTORIES]
    return found


def present_units(target: str) -> set:
    """Every unit with an artifact in `target`'s unit directories."""
    return {"%s/%s" % (relative, found.group(1)) for relative in _unit_directories(target)
            for name in os.listdir(os.path.join(target, *relative.split("/"))) if (found := HASHED.search(name))}


def _incremental_directories(target: str):
    """Rustc unit directories under a profile, optionally below a target triple.
    Never traverse a symlink when reclaiming space."""
    def directories(root):
        if os.path.isdir(root) and not os.path.islink(root):
            with os.scandir(root) as entries:
                for entry in entries:
                    if entry.is_dir(follow_symlinks=False):
                        yield entry.path

    for first in directories(target):
        yield from directories(os.path.join(first, "incremental"))
        for second in directories(first):
            if os.path.basename(second) not in (*UNIT_DIRECTORIES, "incremental"):
                yield from directories(os.path.join(second, "incremental"))


# rustc renames s-<timestamp>-<nonce>-working to a content-hashed
# directory on success. Unknown layouts remain entirely rustc's to manage.
_SESSION = re.compile(r"(s-[a-z0-9]+-[a-z0-9]+)-([a-z0-9]+)")


def _trim_incremental(target: str, excess: int) -> tuple[int, int]:
    """Only on an exclusive checkout. Reclaim stale sessions before units."""
    freed = entries = 0
    units = []
    for unit in _incremental_directories(target):
        # Save the last-write order before removing a stale child changes it.
        if excess > 0:
            units.append((_mtime(unit), unit))
        sessions = []
        with os.scandir(unit) as files:
            for entry in files:
                match = _SESSION.fullmatch(entry.name)
                if match and entry.is_dir(follow_symlinks=False):
                    sessions.append((entry.path, match[1], match[2] == "working"))
        finished = [s for s in sessions if not s[2]]
        if len(sessions) == len(finished) <= 1:
            continue
        # Prefer a usable dep graph to an incomplete newer directory.
        latest = max(finished, key=lambda s: (os.path.isfile(os.path.join(s[0], "dep-graph.bin")),
                                               _mtime(s[0]), s[0]), default=None)
        for session in sessions:
            if session == latest:
                continue
            path, stem, _ = session
            freed += checkout_bytes(path)
            entries += 1
            _clear(path)
            lock = os.path.join(unit, stem + ".lock")
            if (latest is None or stem != latest[1]) and os.path.isfile(lock) and not os.path.islink(lock):
                freed += os.lstat(lock).st_size
                _clear(lock)
    if freed < excess:
        for _, path in sorted(units):
            freed += checkout_bytes(path)
            entries += 1
            _clear(path)
            if freed >= excess:
                break
    return freed, entries


def trim(target: str, kept: dict | None, excess: int = 0) -> dict:
    """Unknown cargo units protect all hashed artifacts. Only an exclusive
    owner may reclaim incremental sessions or shed units over budget."""
    units = {unit for build in (kept or {}).values() for unit in build["units"]}
    freed = entries = 0
    for relative in _unit_directories(target) if kept is not None else ():
        directory = os.path.join(target, *relative.split("/"))
        for name in os.listdir(directory):
            path = os.path.join(directory, name)
            found = HASHED.search(name)
            if found is None or "%s/%s" % (relative, found.group(1)) in units:
                continue
            freed += checkout_bytes(path) if os.path.isdir(path) and not os.path.islink(path) else os.lstat(path).st_size
            entries += 1
            _clear(path)
    stale_bytes, stale_entries = _trim_incremental(target, excess - freed)
    return {"bytes": freed + stale_bytes, "entries": entries + stale_entries}


def owed(entry: dict, fallback: int) -> int:
    """The bytes a live checkout entry's build may still add: its need until its build ends;
    for an entry of another version, which records none, `fallback` while it builds."""
    if "build" not in entry:
        return 0
    return entry.get("need", fallback)


def _recorded(path: str) -> int:
    """A count `built` recorded (a checkout's `size`), 0 when none is; each record is written
    whole (`_record`), so one that does not read is a fault, never unrecorded."""
    try:
        with open(path) as stream:
            return int(stream.read().strip())
    except FileNotFoundError:
        return 0


def _write_json(path: str, value: dict) -> None:
    staged = "%s.%d.tmp" % (path, os.getpid())
    with open(staged, "w") as stream:
        json.dump(value, stream)
    os.replace(staged, path)


def _record(path: str, value: int) -> None:
    staged = "%s.%d.tmp" % (path, os.getpid())
    with open(staged, "w") as stream:
        stream.write(str(value))
    os.replace(staged, path)


def checkout_bytes(directory: str) -> int:
    """The bytes a checkout's files hold now (what `built` records as its `size`)."""
    total = 0
    for parent, _, files in os.walk(directory):
        for name in files:
            try:
                total += os.lstat(os.path.join(parent, name)).st_size
            except FileNotFoundError:
                pass  # removed since listed
    return total


NOTE = "rig: "  # how the rig's own lines start in a phase's log


class Events:
    """A run's numbered events (`events.jsonl`) and each phase's output (`logs/<phase>.log`),
    appended as they happen, so a caller reads them whenever it is connected."""

    def __init__(self, directory: str):
        self._lock = threading.Lock()
        self._path = os.path.join(directory, EVENTS)
        self._logs = os.path.join(directory, "logs")
        os.makedirs(self._logs, exist_ok=True)
        self._sequence = 0
        self.phase = "start"

    def emit(self, event: str, **fields) -> None:
        with self._lock:
            self._sequence += 1
            line = json.dumps(dict({"seq": self._sequence, "event": event, "at": time.time()}, **fields))
            with open(self._path, "a") as stream:
                stream.write(line + "\n")

    def output(self, stream: str, text: str) -> None:
        with self._lock:
            with open(os.path.join(self._logs, self.phase + ".log"), "a") as log:
                log.write(text if stream == "stdout" else "[stderr] " + text)
        self.emit("output", phase=self.phase, stream=stream, text=text)

    def note(self, message: str) -> None:
        self.output("stdout", NOTE + message[:400] + "\n")


def kill_group(process: subprocess.Popen, grace: float) -> None:
    """Terminate the child's whole process group, escalating to a kill after `grace`."""
    if _WINDOWS:
        if process.poll() is None:
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(process.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + grace
    while process.poll() is None and time.monotonic() < deadline:
        time.sleep(0.05)
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


class Watch:
    """One job's watch for its hang (see the module documentation): the processes of its group
    that report on SIGUSR1 (`stacks-<pid>.txt` in `directory`), each asked once, when `held()`
    passes `estimate` or its test results stall."""

    def __init__(self, directory: str, group: int, held, estimate: float, emit):
        self.directory, self.group, self.held, self.estimate, self.emit = directory, group, held, estimate, emit
        self.asked = set()
        self.unanswered = False  # said that it had reason to ask but no process to ask
        self.last = None  # when the last test result was printed
        self.gaps = []  # the recent gaps between test results, seconds

    def saw(self, text: str) -> None:
        if not TEST_RESULT.match(text):
            return
        now = time.monotonic()
        if self.last is not None:
            self.gaps = (self.gaps + [now - self.last])[-STALL_RECENT:]
        self.last = now

    def reason(self):
        """Why the job's processes are to report now, or None."""
        if self.held() >= self.estimate:
            return "its held time passed its %ds estimate" % self.estimate
        if self.last is None:
            return None
        stalled = time.monotonic() - self.last
        threshold = max(STALL_FLOOR, STALL_FACTOR * max(self.gaps, default=0.0))
        if stalled >= threshold:
            return "no test result for %ds (%d times the longest recent gap, at least %ds)" % (
                stalled, STALL_FACTOR, STALL_FLOOR)
        return None

    def check(self) -> None:
        if _WINDOWS:
            return  # no SIGUSR1
        why = self.reason()
        if why is None:
            return
        for name in sorted(os.listdir(self.directory)):
            found = REPORTS.match(name)
            pid = int(found.group(1)) if found else None
            if pid is None or pid in self.asked:
                continue
            try:
                if os.getpgid(pid) != self.group:
                    continue  # not the job's (a pid reused since)
                os.kill(pid, signal.SIGUSR1)
            except ProcessLookupError:
                continue  # ended
            self.asked.add(pid)
            self.emit(pid, os.path.join("logs", "stacks", name), why)
        if not self.asked and not self.unanswered:
            self.unanswered = True
            self.emit(None, None, why)  # nothing of the job reports its stacks: said once


def _cache_reachable() -> bool:
    """A TCP accept alone can be a transparent proxy in an isolated builder."""
    import http.client
    import ipaddress

    from .cache import BIND, PORT

    connection = http.client.HTTPConnection(BIND, PORT, timeout=1.5)
    try:
        connection.connect()
        address = ipaddress.ip_address(connection.sock.getsockname()[0])
        if address not in ipaddress.ip_network("100.64.0.0/10"):
            return False
        connection.request("GET", "/health")
        with connection.getresponse() as reply:
            if reply.status != 200:
                return False
            health = json.loads(reply.read(4096))
            return isinstance(health, dict) and {"entries", "hits", "puts"} <= health.keys()
    except (OSError, http.client.HTTPException, ValueError):
        return False
    finally:
        connection.close()


def _probe_output(env: dict, *argv: str) -> str:
    try:
        result = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=3)
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout if result.returncode == 0 else ""


def mold_version(env: dict) -> str:
    """Only use mold if rustc's default link driver actually selects it."""
    if shutil.which("mold", path=env["PATH"]):
        version = _probe_output(env, "cc", "-fuse-ld=mold", "-Wl,--version")
        if version.startswith("mold "):
            return version.splitlines()[0]
    return ""


def supports_webdav(env: dict) -> bool:
    """The multilevel disk/WebDAV configuration needs a recent, WebDAV-enabled binary."""
    cache = env.get("MAGNITUDE_SCCACHE", "sccache")
    if not cache or not shutil.which(cache, path=env["PATH"]):
        return False
    version = re.match(r"sccache (\d+)\.(\d+)", _probe_output(env, cache, "--version"))
    return bool(version and tuple(map(int, version.groups())) >= (0, 19)
                and re.search(r"WebDAV:\s+true", _probe_output(env, cache, "--help")))


def compiler_variable(name: str) -> bool:
    """Build inputs inherited from a login session. Never copy arbitrary Cargo
    variables (notably registry credentials) into the controller's run plan."""
    return (name in {
        "RUSTFLAGS", "RUSTUP_TOOLCHAIN", "RUSTC", "CC", "CXX", "CFLAGS", "CXXFLAGS",
        "SDKROOT", "MACOSX_DEPLOYMENT_TARGET", "CUDA_HOME", "CUDA_PATH", "RUSTC_BOOTSTRAP",
        "CARGO_HOME", "CARGO_ENCODED_RUSTFLAGS", "CARGO_BUILD_RUSTFLAGS", "CARGO_BUILD_TARGET",
        "CARGO_BUILD_RUSTC", "CARGO_BUILD_RUSTDOC", "CARGO_BUILD_RUSTDOCFLAGS",
        "CARGO_ENCODED_RUSTDOCFLAGS", "RUSTDOCFLAGS",
    } or name.startswith(("CARGO_PROFILE_", "CARGO_TARGET_")) and name != "CARGO_TARGET_DIR")


def build_environment(env: dict, local: bool, root: str | None = None) -> dict:
    """Probe build tools once on connect. Feed effective flags back to the controller
    before it computes keys, including on the controller's own local rig."""
    found = {name: value for name, value in os.environ.items()
             if compiler_variable(name) and name not in env and not name.endswith("_INCREMENTAL")}
    if _WINDOWS:
        return found
    from .cache import ENDPOINT, LOOPBACK_ENDPOINT

    user_tool_path()
    probe = dict(os.environ, **env)

    linux = sys.platform == "linux"
    home = None
    if (linux and platform.machine() == "x86_64") or (sys.platform == "darwin" and platform.machine() == "arm64"):
        from pathlib import Path

        from .checkout_projection import inherits_config
        from .setup import aligned_cargo_home

        if root is None or not inherits_config(Path(root) / "checkouts"):
            home = aligned_cargo_home(probe)
            if home:
                found["CARGO_HOME"] = home
    if linux and not any(name.endswith(("_LINKER", "RUSTFLAGS")) for name in probe):
        if version := mold_version(probe):
            found["CARGO_BUILD_RUSTFLAGS"] = "-Clink-arg=-fuse-ld=mold"
            found["MAGNITUDE_MOLD"] = version

    if "SCCACHE_WEBDAV_ENDPOINT" not in env and supports_webdav(probe):
        if _cache_reachable():
            found["SCCACHE_WEBDAV_ENDPOINT"] = ENDPOINT
        elif linux and not local:  # the controller can reverse-forward the cache over SSH
            found["SCCACHE_WEBDAV_ENDPOINT"] = LOOPBACK_ENDPOINT
    if home and found.get("SCCACHE_WEBDAV_ENDPOINT"):
        if linux and os.getuid() != 0:
            from . import build_namespace

            if build_namespace.available():
                found["MAGNITUDE_BUILD_LAYOUT"] = "namespace"
        else:
            from . import checkout_projection

            if checkout_projection.available():
                found["MAGNITUDE_BUILD_LAYOUT"] = "projection"
    return found


def _child_env(request: dict) -> dict:
    """The controller owns Cargo's profile policy. Global overrides inherited
    from a login shell would defeat it and escape the build key."""
    env = dict(os.environ)
    declared = request.get("env", {})
    if "CARGO_TARGET_DIR" in declared:
        for name in list(env):
            if compiler_variable(name) or name in ("CARGO_INCREMENTAL", "CARGO_BUILD_INCREMENTAL"):
                del env[name]
        endpoint = declared.get("SCCACHE_WEBDAV_ENDPOINT")
        if endpoint:
            # The daemon reads backend configuration only at startup. Isolate it
            # from user daemons and other routes, and never forward login credentials.
            for name in list(env):
                if name.startswith("SCCACHE_"):
                    del env[name]
            route = hashlib.sha256(endpoint.encode()).hexdigest()[:12]
            disk = os.path.expanduser(f"~/.cache/mrig/sccache-{route}")
            # The home volume may be different from the checkout volume.
            # A WebDAV-only daemon cannot reuse a disk writer's socket.
            if volume(disk)[1] >= SYSTEM_FLOOR + 2 * GiB:
                env.update(SCCACHE_DIR=disk, SCCACHE_CACHE_SIZE="2G",
                           SCCACHE_MULTILEVEL_CHAIN="disk,webdav")
            else:
                route += "-remote"
            env.update(SCCACHE_SERVER_UDS=os.path.expanduser(f"~/.mrig-{route}.sock"),
                       SCCACHE_WEBDAV_DISABLE_CREATE_DIR="true")
    env.update(declared)
    return env


def _start_build_cache(request: dict, env: dict, on_output) -> None:
    """Serialize cold startup across runners before Cargo fans out to rustc.
    Only manage the per-route socket selected by _child_env. An explicit
    server belongs to its caller, as does the user's default daemon."""
    declared = request.get("env", {})
    if (_WINDOWS or request["argv"][:1] != ["cargo"] or "CARGO_TARGET_DIR" not in declared
            or not declared.get("SCCACHE_WEBDAV_ENDPOINT")
            or "SCCACHE_SERVER_UDS" in declared or "SCCACHE_SERVER_PORT" in declared):
        return
    import fcntl

    cache = env.get("MAGNITUDE_SCCACHE", "sccache")
    if cache in ("", "0", "false", "False"):
        return
    address = env["SCCACHE_SERVER_UDS"]
    try:
        with open(address + ".lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with socket.socket(socket.AF_UNIX) as client:
                client.settimeout(1)
                if client.connect_ex(address) == 0:
                    return
            # sccache handles stale sockets and returns only when ready.
            subprocess.run([cache, "--start-server"], env=env, check=True, timeout=10,
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as error:
        env["MAGNITUDE_SCCACHE"] = "0"
        on_output("stderr", f"agent: sccache unavailable ({error}), compiling directly\n")


@contextlib.contextmanager
def _cargo_view(request: dict, check_stop):
    """Run one release compilation under the checkout path selected at probe.
    Only Cargo and its descendants see this view. The slot remains the owner
    of the source, target and wrapper for the full lifetime of the build."""
    layout = request.get("build_layout")
    if not layout:
        yield request
        return
    from .provenance import relocate

    checkout = os.path.dirname(request["cwd"])
    if layout == "namespace":
        from . import build_namespace

        projection = contextlib.nullcontext((build_namespace.CHECKOUT, None))
    elif layout == "projection":
        from . import checkout_projection

        projection = checkout_projection.projection(checkout, check_stop)
    else:
        raise ValueError(f"unknown build layout: {layout}")
    with projection as (view, lock):
        env = {key: relocate(value, checkout, view) for key, value in request["env"].items()}
        env["MAGNITUDE_LOCAL_CHECKOUT"] = checkout
        env["PWD"] = env["MAGNITUDE_SOURCE_ROOT"]
        argv = []
        for arg in request["argv"]:
            option, sep, value = arg.partition("=") if arg.startswith("-") else ("", "", arg)
            argv.append(option + sep + relocate(value, checkout, view))
        # The Linux supervisor changes directory only after binding the slot.
        cwd = request["cwd"] if layout == "namespace" else env["PWD"]
        yield dict(request, argv=argv, cwd=cwd, env=env, projection_lock=lock)


class Child:
    """One command in its own process group, its output passed on line by line and its
    standard output kept."""

    def __init__(self, request: dict, on_output, *, whole: bool, check_stop, checkout_fds):
        env = _child_env(request)
        argv, data = request["argv"], request.get("input")
        options = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if _WINDOWS
                   else {"start_new_session": True})
        channel = contextlib.nullcontext((None, None))
        if request.get("build_layout") == "namespace":
            from . import build_namespace

            argv, env, data = build_namespace.launch(invocation()[0], env["MAGNITUDE_LOCAL_CHECKOUT"], argv, env)
            channel = build_namespace.channel(checkout_fds)
        else:
            _start_build_cache(request, env, on_output)
            if request.get("build_layout") == "projection":
                checkout_fds += (request["projection_lock"].fileno(),)
            if not _WINDOWS:
                options["pass_fds"] = checkout_fds
        check_stop()  # Cache startup may itself have waited on another runner.
        with channel as (reader, writer):
            self.process = subprocess.Popen(
                argv,
                cwd=request.get("cwd"),
                env=env,
                stdin=reader if reader else (subprocess.DEVNULL if data is None else subprocess.PIPE),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                **options,
            )
            sink = writer.makefile("wb") if writer else self.process.stdin
        self._on_output = on_output
        self._whole = whole  # its output is read: kept whole, never cut (`LINE_HEAD`)
        self.stdout = []
        self.code = None
        self._pumps = [
            threading.Thread(target=self._pump, args=(self.process.stdout, "stdout"), daemon=True),
            threading.Thread(target=self._pump, args=(self.process.stderr, "stderr"), daemon=True),
        ]
        for pump in self._pumps:
            pump.start()
        if data is not None:
            threading.Thread(target=self._feed, args=(sink, data), daemon=True).start()
        self.finished = threading.Event()
        threading.Thread(target=self._wait, daemon=True).start()

    def _feed(self, sink, data: str) -> None:
        try:
            with sink:
                sink.write(data.encode())
        except (BrokenPipeError, ConnectionResetError):
            pass  # the child ended before reading its input; its exit says why

    def _pump(self, stream, name: str) -> None:
        for line in iter(self._readline(stream), b""):
            text = line.decode("utf-8", "replace")
            if name == "stdout" and self._whole:
                self.stdout.append(text)
            self._on_output(name, text)

    def _readline(self, stream):
        """The stream's next line: whole for a step whose output is read; else at most its
        `LINE_HEAD` bytes and its last `LINE_TAIL`, what lies between counted, never held."""
        if self._whole:
            return stream.readline

        def bounded() -> bytes:
            head = stream.readline(LINE_HEAD)
            if len(head) < LINE_HEAD or head.endswith(b"\n"):
                return head
            elided, tail = 0, b""
            while True:
                piece = stream.readline(LINE_HEAD)
                tail = (tail + piece)[-LINE_TAIL:]
                elided += len(piece)
                if not piece or piece.endswith(b"\n"):
                    break
            elided -= len(tail)
            return head + b" [... %d bytes of this line not kept by the rig ...] " % elided + tail

        return bounded

    def _wait(self) -> None:
        code = self.process.wait()
        if not _WINDOWS:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        deadline = time.monotonic() + OUTPUT_GRACE_SECONDS
        for pump in self._pumps:
            pump.join(max(0.0, deadline - time.monotonic()))
        if any(pump.is_alive() for pump in self._pumps):
            self._on_output("stderr", "agent: the command exited %d, but a process that left its group still "
                                      "holds its output open; its exit is the step's, not waited on further\n" % code)
        self.code = code
        self.finished.set()

    def kill(self) -> None:
        kill_group(self.process, TERMINATE_GRACE_SECONDS)
        self.finished.wait(TERMINATE_GRACE_SECONDS)


def user_tool_path() -> None:
    """Put the user's tool directories (uv, cargo) first on PATH for every child."""
    home = os.path.expanduser("~")
    tools = [os.path.join(home, ".local", "bin"), os.path.join(home, ".cargo", "bin")]
    os.environ["PATH"] = os.pathsep.join(tools + [os.environ.get("PATH", "")])


def _public(entry: dict) -> dict:
    return {k: entry[k] for k in ("kind", "who", "run", "purpose", "estimate", "started", "state") if k in entry}


class Failed(Exception):
    """The run ends here: a step failed, or it was stopped."""


class Moved(Failed):
    """The run ends here, stopped while it queued to start on another host (`stop --queued`)."""


class Runner:
    """Carries out one run's plan to its end; see the module documentation."""

    def __init__(self, rig: Rig, run: str, secrets: dict | None = None):
        self.rig = rig
        self.directory = rig.run(run)
        self._secrets = dict(secrets or {})
        with open(os.path.join(self.directory, PLAN)) as stream:
            self.plan = json.load(stream)
        self.events = Events(self.directory)
        # The stops asked (`stop`): plainly, and to move the run to another host; and whether it
        # has been granted its build, which voids a stop to move asked at any time.
        self.stopped = self.move_asked = self.granted = False
        info = dict(self.plan["info"], run=run, started=time.time(), protocol=PROTOCOL,
                    pid=os.getpid(), hostname=socket.gethostname())
        self.session = Session(rig, info)
        self.session.on_account = lambda waited, waiting: self.events.emit("queue", waited=waited, waiting=waiting)
        self.child = None
        self.codes = {}
        self.skipped = {}  # job name -> skip reason (failed prerequisite or failed side)
        self.failed_sides = {}  # side -> (job_name, exit_code, concise_reason)
        self.phases = []
        self.bound = {}  # `{NAME}` in later operations: `capture:C` and `checkout:SIDE`
        self.checkouts = {}  # side -> its checkout's name
        self.shared = set()  # the sides sharing a checkout their tree is installed in
        self.cached = set()  # the sides satisfied by a verified cached output (checkout/install/build skipped)
        self.required = {}  # side -> required relative executables under `target/`
        # What the current build's cargo steps reference (None before its first), and whether one
        # left it unknown (`_units`).
        self.units, self.unknown = None, False
        self.tests = []  # the test executables the current build's cargo steps produced, resolved: (executable, manifest, target, kind)
        self.scripts = {}  # its build scripts' executables, by package id
        self.build_scripts = {}  # its build scripts' executables, by the output directory each run wrote
        self.outputs = {}  # side -> its build output's directory
        self._phase_started = time.monotonic()

    def enter(self, phase: str) -> None:
        now = time.monotonic()
        if self.events.phase != "start":
            self.phases.append({"phase": self.events.phase, "seconds": round(now - self._phase_started, 3)})
        self.events.phase, self._phase_started = phase, now
        self.events.emit("phase", phase=phase)

    def _fill(self, text: str) -> str:
        for name, value in self.bound.items():
            text = text.replace("{%s}" % name, value)
        return text

    def claim(self, ops) -> None:
        """Lease hits first, then reserve all checkouts against one snapshot."""
        pending = []
        for op in ops:
            side = op["side"]
            required = list(op.get("required") or ())
            self.required[side] = required
            unless = self._fill(op["unless"]) if "unless" in op else None
            if unless is not None and os.path.exists(unless):
                self.cached.add(side)
                self.events.note("skipped checkout and build for %s: %s exists" % (side, unless))
            elif (not op.get("keeps", False)
                  and self.session.try_hold_cached_output(op["output"], required)):
                self.cached.add(side)
                self.outputs[side] = os.path.join(self.rig.root, OUTPUTS, op["output"])
                self.bound["output:" + side] = self.outputs[side]
                self.events.emit("held", kind="output:" + op["output"])
                self.events.note("output cache hit for %s: reusing verified output %s "
                                 "(skipping checkout, install, and build)" % (side, self.outputs[side]))
            else:
                pending.append(op)
        if not pending:
            return
        reported = None
        while True:
            self._check_stop()
            claims, others = self.session.claim_group(pending)
            if claims:
                break
            if [e.get("run") for e in others] != reported:
                reported = [e.get("run") for e in others]
                self.events.note("waiting for a checkout behind %s" % ", ".join(
                    "%s %s" % (e["kind"], e.get("run")) for e in others))
                self.events.emit("waiting", kind="checkout", blocking=[_public(e) for e in others])
            time.sleep(POLL_SECONDS)
        for op, (name, shared) in zip(pending, claims):
            side = op["side"]
            self.checkouts[side] = name
            self.bound["checkout:" + side] = self.rig.checkout(name)
            self.events.emit("held", kind="checkout:" + name)
            if shared:
                self.shared.add(side)
                self.events.note("checkout %s for %s, shared with the live runs of this tree and build" % (name, side))
            else:
                self.events.note("checkout %s for %s" % (name, side))
            self.session.hold_output(op["output"], self.required[side])
            self.outputs[side] = os.path.join(self.rig.root, OUTPUTS, op["output"])
            self.bound["output:" + side] = self.outputs[side]

    def _move_in(self, staged: str, place: str, *rest) -> bool:
        """Move `staged` to `place` under the guard, with `rest` (path, value) written after as
        JSON, unless `place` is there: made by another live run of the same tree and build. Whether
        it moved; one that did not is removed."""

        def move():
            if os.path.exists(place):
                return False
            os.rename(staged, place)
            for path, value in rest:
                _write_json(path, value)
            return True

        moved = self.rig.guarded(move)
        if not moved:
            shutil.rmtree(staged)
        return moved

    def snapshot(self, side: str) -> None:
        """Give the side's output the tree just installed in its checkout, once: its source
        hard-linked file by file (an install replaces a file whole, so a link keeps the bytes it
        was made of). Built aside and moved in, so a run of the same tree that made it first wins."""
        output, checkout = self.outputs[side], self.rig.checkout(self.checkouts[side])
        if os.path.isdir(os.path.join(output, "src")):
            return
        staged = os.path.join(output, ".src.%d" % os.getpid())
        _link_tree(os.path.join(checkout, "src"), staged)
        self._move_in(staged, os.path.join(output, "src"))

    def materialize(self, side: str, proven: str) -> int:
        """Complete the side's output from its build, once: every executable of the target's
        profile and example directories that its build provenance (`proven`, its record) kept,
        and every test executable the build produced, linked at
        its path under the output's `target`, the list of the test executables with their
        packages' directories in the output's source (`TESTS`), and the build provenance
        (`OUTPUT_PROVENANCE`) matching those executables. When another build of the same tree and
        build already completed a verified output satisfying `self.required[side]`, its
        `OUTPUT_PROVENANCE` replaces `proven` so the run's provenance names the exact executables
        its jobs execute. If an existing `target` fails `_output_verified`, it is retired under
        `guard.lock` and replaced atomically, publishing `OUTPUT_DONE` last. The executables linked."""
        output, checkout = self.outputs[side], self.rig.checkout(self.checkouts[side])
        tests, self.tests, self.scripts, self.build_scripts = self.tests, [], {}, {}
        output_provenance = os.path.join(output, OUTPUT_PROVENANCE)
        required = self.required.get(side, ())
        if _output_verified(output, required):
            if os.path.exists(output_provenance):
                shutil.copyfile(output_provenance, proven)
            return 0
        target, into = os.path.realpath(os.path.join(checkout, "target")), os.path.join(output, "target")
        staged = os.path.join(output, ".target.%d" % os.getpid())
        os.makedirs(staged)
        with open(proven) as stream:
            proof = json.load(stream)
        executables = set(proof["kept"]) | {path for path, *_ in tests}
        for path in executables:
            relative = os.path.relpath(path, target)
            os.makedirs(os.path.dirname(os.path.join(staged, relative)), exist_ok=True)
            os.link(path, os.path.join(staged, relative))
        source = os.path.realpath(os.path.join(checkout, "src"))
        listed = []
        for path, manifest, name, kind in tests:
            package = os.path.relpath(os.path.dirname(manifest), source)
            listed.append({"executable": os.path.join(into, os.path.relpath(path, target)),
                           "directory": os.path.join(output, "src", package),
                           "binary": binary_key(package, kind, name)})
        trash = os.path.join(self.rig.directory, TRASH)

        def publish():
            if _output_verified(output, required):
                return False
            if os.path.exists(into):
                os.makedirs(trash, exist_ok=True)
                os.rename(into, os.path.join(trash, "target-%s-%d-%d" % (side, os.getpid(), time.time_ns())))
            _clear(os.path.join(output, OUTPUT_DONE))
            os.rename(staged, into)
            for path, value in (
                (os.path.join(output, TESTS), listed),
                (output_provenance, proof),
                (os.path.join(output, OUTPUT_USED), _now()),
                (os.path.join(output, OUTPUT_DONE), _now()),
            ):
                _write_json(path, value)
            return True

        moved = self.rig.guarded(publish)
        if not moved:
            shutil.rmtree(staged, ignore_errors=True)
            if os.path.exists(output_provenance):
                shutil.copyfile(output_provenance, proven)
        else:
            for name in _directories(trash):
                _remove_tree(os.path.join(trash, name))
            _record(os.path.join(output, "size"), checkout_bytes(output))
        return len(executables) if moved else 0

    def _units(self, request: dict):
        """For a cargo build step whose units the build keeps (`CARGO_BUILDS`, with the run's
        target): the step with cargo's JSON messages in place of its own format, and the output
        it is carried out with, which shows what that format would have (each diagnostic as
        cargo renders it, its own lines as they are) and adds the paths of each unit's artifacts
        and each build script's output directory to `paths`; None for any other step. A cargo
        build step in a format of its own leaves the build's units unknown (`self.unknown`)."""
        argv = request["argv"]
        if argv[:1] != ["cargo"] or len(argv) < 2 or argv[1] not in CARGO_BUILDS or "CARGO_TARGET_DIR" not in request["env"]:
            return None
        formats = [argument for argument in argv if argument.startswith("--message-format")]
        if formats not in ([], ["--message-format=short"]):
            self.unknown = True
            return None
        messages = "--message-format=json-diagnostic-short" if formats else "--message-format=json-render-diagnostics"
        argv = [argument for argument in argv if not argument.startswith("--message-format")]
        paths = []
        local = os.fspath
        if request.get("build_layout"):
            from .provenance import local_paths

            local = local_paths(request["env"])

        def output(stream: str, text: str) -> None:
            message = None
            if stream == "stdout" and text.startswith("{"):
                try:
                    message = json.loads(text)
                except ValueError:
                    pass
            if message is None:
                self.events.output(stream, text)
            elif message.get("reason") == "compiler-message":
                self.events.output("stderr", message["message"]["rendered"])
            elif message.get("reason") == "compiler-artifact":
                paths.extend(map(local, message["filenames"]))
                if "custom-build" in message["target"]["kind"]:
                    self.scripts[message["package_id"]] = local(message["filenames"][0])
                if message.get("executable") and message["profile"]["test"]:
                    target = message["target"]
                    # Resolved here, on the host they belong to: the controller reads them as they are.
                    self.tests.append((os.path.realpath(local(message["executable"])),
                                       os.path.realpath(local(message["manifest_path"])), target["name"],
                                       target_kind(target["kind"])))
            elif message.get("reason") == "build-script-executed":
                paths.append(local(message["out_dir"]))
                # None where configuration overrides the script (`links`): nothing compiled it.
                self.build_scripts[local(message["out_dir"])] = self.scripts.get(message["package_id"])

        return dict(request, argv=argv[:2] + [messages] + argv[2:]), output, paths

    def stop(self, moving: bool) -> None:
        """A signal's handler: record the stop asked, `moving`, to start the run on another host.
        Each stop sets only its own flag, so none undoes another."""
        if moving:
            self.move_asked = True
        else:
            self.stopped = True

    def _stopping(self) -> bool:
        """Whether the run is to end: stopped plainly, or to move while its build is not granted.
        The runner, which owns the grant, judges a stop to move against it, so one asked while it
        waited for the grant is void once it is granted."""
        return self.stopped or (self.move_asked and not self.granted)

    def _check_stop(self) -> None:
        if self._stopping():
            raise Failed("stopped by mrig stop") if self.stopped else Moved("stopped by mrig to start on another host")

    def hold(self, kind: str) -> None:
        reported = None
        entered = False
        while True:
            self._check_stop()
            if not entered:
                others = self.session.request(kind)
                entered = not others
            blockers = [_public(e) for e in (self.session.blocking(kind) if entered else others)]
            if not blockers:
                self.granted = self.granted or kind == "build"
                self.events.emit("held", kind=kind)
                return
            if [b.get("run") for b in blockers] != reported:
                reported = [b.get("run") for b in blockers]
                shown = ", ".join("%s %s" % (b["kind"], b.get("run")) for b in blockers)
                self.events.note("waiting for %s behind %s" % (kind, shown))
                self.events.emit("waiting", kind=kind, blocking=blockers)
            time.sleep(POLL_SECONDS)

    def make_room(self, side: str, host: str) -> None:
        """Evict until the building checkouts' needs fit; short of it, wait for the live runs'
        checkouts that would cover it, without the install hold, then evict again; fail when
        even they could not (see the module documentation). A side sharing its checkout adds
        nothing, so it needs no room: its holders' build made it."""
        if side in self.shared:
            return
        reported = None
        while True:
            evicted = self.session.evict(self.checkouts[side])
            if evicted["removed"]:
                self.events.note("evicted least recently used %s" % evicted["removed"])
                self.events.emit("evicted", removed=evicted["removed"], freed_bytes=evicted["freed_bytes"])
            needed, free = evicted["needed_bytes"], evicted["free_bytes"]
            if free >= needed:
                self.session.release("room")
                return
            short = (needed - free) / 1e9
            if free + evicted["releasable_bytes"] < evicted["own_bytes"]:
                raise Failed(
                    "%s: its building checkouts may grow by %.1f GB but only %.1f GB is free beyond "
                    "the volume's floor (`SYSTEM_FLOOR`) with "
                    "every unheld checkout and ended run evicted (%.1f GB short), and the live runs' "
                    "checkouts would not cover its own %.1f GB as they end"
                    % (host, needed / 1e9, free / 1e9, short, evicted["own_bytes"] / 1e9))
            if "room" not in self.session.entries:
                self.session.request("room")
            if evicted["releasing"] != reported:
                reported = evicted["releasing"]
                self.events.note("waiting for room: %.1f GB short until %s end" % (short, ", ".join(reported)))
                self.events.emit("waiting", kind="room", blocking=[
                    {"kind": "disk", "run": run, "state": "held"} for run in reported])
            self.session.release("install")
            runs = lambda: self.rig.guarded(lambda: {e["run"] for e in self.rig.live()})
            releasing = set(evicted["releasing"])
            while releasing and releasing <= runs():  # until one of them ends: what frees room
                self._check_stop()
                time.sleep(POLL_SECONDS)
            self.hold("install")

    def _skip_reason(self, op: dict):
        """Why this op's job should be skipped: a prerequisite job failed/skipped, or its side
        already failed in an earlier round of the same comparison."""
        for req in op.get("requires") or ():
            if req in self.skipped:
                return "prerequisite %s was skipped (%s)" % (req, self.skipped[req])
            if req in self.codes and self.codes[req] != 0:
                return "prerequisite %s exited %d" % (req, self.codes[req])
        side = op.get("stop_side")
        if side and side in self.failed_sides:
            first_job, first_code, first_reason = self.failed_sides[side]
            if first_reason:
                return "side %s already failed in %s (exit %d: %s)" % (side, first_job, first_code, first_reason)
            return "side %s already failed in %s (exit %d)" % (side, first_job, first_code)
        return None

    def execute(self, op: dict) -> None:
        if op.get("build_side") in self.cached or op.get("install") in self.cached:
            return
        reason = self._skip_reason(op)
        if reason is not None:
            if "job" in op:
                self.skipped[op["job"]] = reason
                self.events.note("skipped job %s: %s" % (op["job"], reason))
                self.events.emit("skipped", job=op["job"], reason=reason)
            else:
                self.events.note("skipped step: %s" % reason)
            return
        argv = [self._fill(argument) for argument in op["argv"]]
        unless = self._fill(op["unless"]) if "unless" in op else None
        if unless is not None and os.path.exists(unless):
            self.events.note("skipped `%s`: %s exists" % (" ".join(argv)[:160], unless))
            return
        request = dict(op, argv=argv, cwd=self._fill(op["cwd"]),
                       env={k: self._fill(v) for k, v in op.get("env", {}).items()})
        for name in op.get("secret_env", ()):
            value = self._secrets.get(name)
            if value and name not in request["env"] and not os.environ.get(name):
                request["env"][name] = value
        request["env"].setdefault(
            "CARGO_BUILD_JOBS",
            str(cargo_build_jobs(self.rig.cpu_cores_physical, self.rig.max_builds)),
        )
        if "install" in op and op["install"] in self.shared:
            self.events.note("skipped `%s`: checkout %s holds this tree" % (" ".join(argv)[:160], self.checkouts[op["install"]]))
            return
        short = short_volumes(self.rig.root, request["env"])
        if short:
            raise Failed(short_reason(short))
        if "tests" in op:  # the build's test executables, for its provenance step
            _write_json(self._fill(op["tests"]), {"tests": [list(test) for test in self.tests],
                                                  "build_scripts": self.build_scripts})
        self.events.note("$ " + " ".join(argv))
        watch = None
        if "job" in op:
            stacks = os.path.join(self.directory, "logs", "stacks")
            os.makedirs(stacks, exist_ok=True)
            request["env"] = dict(request["env"], **{STACKS: stacks})
        output, paths = self.events.output, None
        tail = []
        if "job" in op:
            def output(stream: str, text: str) -> None:
                if watch is not None:
                    watch.saw(text)
                for line in text.splitlines():
                    stripped = line.strip()
                    if stripped:
                        tail.append(stripped)
                        if len(tail) > 32:
                            del tail[:-32]
                self.events.output(stream, text)

        def run_once(req: dict) -> tuple[int, str]:
            nonlocal watch, paths
            watch = None
            emit = output
            if not {"job", "install", "capture", "stdout_to"} & set(op) and (found := self._units(req)) is not None:
                req, emit, paths = found
            try:
                self.child = Child(req, emit, whole="capture" in op or "stdout_to" in op,
                                   check_stop=self._check_stop, checkout_fds=self.session.checkout_fds())
            except (FileNotFoundError, PermissionError) as error:
                # The command cannot run, as a shell reports it: 127 not found, 126 not executable.
                self.events.output("stderr", "agent: %s\n" % error)
                return (127 if isinstance(error, FileNotFoundError) else 126), ""
            if "job" in op:
                watch = Watch(stacks, self.child.process.pid, self._held, self.session.info["estimate"], self._asked)
            while not self.child.finished.wait(POLL_SECONDS):
                if self._stopping():
                    self.child.kill()
                if watch is not None:
                    watch.check()
            code, stdout = self.child.code, "".join(self.child.stdout)
            self._check_stop()
            return code, stdout

        # Fast-path frozen `uv sync` offline against UV_CACHE_DIR, falling back to online only on
        # a cache miss so routine builds never block on or fail from PyPI network round-trips.
        if "job" not in op and argv[:3] == ["uv", "sync", "--frozen"] and "--offline" not in argv:
            offline = dict(request, argv=[*argv[:2], "--offline", *argv[2:]])
            code, stdout = run_once(offline)
            if code not in (0, 126, 127):
                self.events.note("uv sync --offline missed cache (exited %d); retrying online" % code)
                code, stdout = run_once(request)
        else:
            with _cargo_view(request, self._check_stop) as view:
                try:
                    code, stdout = run_once(view)
                finally:
                    # On a runner exception, stop the child before unlinking its cwd.
                    if self.child is not None and not self.child.finished.is_set():
                        self.child.kill()
        self.events.emit("exited", code=code)
        if "job" in op:
            self.codes[op["job"]] = code
            if code != 0 and op.get("stop_side") and op["stop_side"] not in self.failed_sides:
                self.failed_sides[op["stop_side"]] = (op["job"], code, _failure_summary(tail))
        elif op.get("check", True) and code != 0:
            # Each path by its name, so the command shows what it ran whatever root it lies in.
            named = " ".join(os.path.basename(argument) if os.path.isabs(argument) else argument for argument in argv)
            raise Failed("`%s` exited %d" % (named[:160], code))
        if "install" in op:  # its output has the tree before any run can share the checkout
            self.snapshot(op["install"])
            self.session.installed(self.checkouts[op["install"]])
        if paths is not None:
            self.units = (self.units or set()) | units_of(request["env"]["CARGO_TARGET_DIR"], paths)
        if "capture" in op:
            lines = stdout.strip().splitlines()
            self.bound["capture:" + op["capture"]] = lines[-1] if lines else ""
        if "stdout_to" in op:
            with open(op["stdout_to"], "w") as stream:
                stream.write(stdout)

    def _held(self) -> float:
        """The run's held time now (`account`)."""
        session = self.session
        return account(session.info["started"], {"waited": session._waited, "since": session._since}, time.time())[1]

    def _asked(self, pid, path, why: str) -> None:
        if pid is None:
            self.events.note("%s, but no live process of the job reports its stacks (none registered, or none left)"
                             % why)
        else:
            self.events.note("asked process %d for its stacks: %s; they go to %s" % (pid, why, path))
        self.events.emit("stacks", pid=pid, path=path, reason=why)

    def operate(self, op: dict) -> None:
        kind = op["op"]
        if kind == "phase":
            self.enter(op["phase"])
        elif kind == "hold":
            if op.get("side") in self.cached:
                return
            for_sides = op.get("for_sides")
            if for_sides and all(s in self.cached for s in for_sides):
                return
            self.hold(op["kind"])
        elif kind == "release":
            if op.get("side") in self.cached:
                return
            for_sides = op.get("for_sides")
            if for_sides and all(s in self.cached for s in for_sides):
                return
            self.session.release(op["kind"])
        elif kind == "evict":
            if op["side"] in self.cached:
                return
            self.make_room(op["side"], op["host"])
        elif kind == "run":
            self.execute(op)
        elif kind == "built":
            side = op["side"]
            if side in self.cached:
                if side in self.outputs:
                    output_provenance = os.path.join(self.outputs[side], OUTPUT_PROVENANCE)
                    if os.path.exists(output_provenance) and op.get("provenance"):
                        os.makedirs(os.path.dirname(op["provenance"]), exist_ok=True)
                        shutil.copyfile(output_provenance, op["provenance"])
                    self.events.note("reused cached output %s for %s (skipped build)" % (self.outputs[side], side))
                return
            seconds = time.monotonic() - self._phase_started
            name = self.checkouts[side]
            units = None if self.unknown else self.units
            self.units, self.unknown = None, False
            # Before the trim: what the provenance record kept is linked into the output while
            # the checkout still holds all of it.
            linked = self.materialize(side, op["provenance"])
            shared = side in self.shared
            if shared:
                self.session.shared_built(name)
            else:
                built = self.session.built(name, seconds, units)
            if op["release"]:
                self.session.release("checkout:" + name)
                self.events.note("released checkout %s: this run's later steps read its build output %s (%d executables)"
                                 % (name, self.outputs[side], linked))
            else:
                self.events.note("kept checkout %s: a job of %s reads it" % (name, side))
            if shared:  # it built nothing of its own, so it adds nothing to reclaim
                self.events.note("checkout %s is shared: its holders' build records and trims it" % name)
            else:
                self._reclaim(built)
        else:
            raise Failed("unknown operation %s" % op)

    def _reclaim(self, built: dict) -> None:
        """Report what the build added and trimmed (`Session.built`), then keep the rig's
        checkouts within its share of the volume."""
        trimmed = built["trimmed"]
        self.events.note("checkout holds %.1f GB, %.1f GB added by this build; trimmed %.1f GB its kept builds "
                         "no longer reference: %d unit artifacts"
                         % (built["bytes"] / 1e9, built["added_bytes"] / 1e9, trimmed["bytes"] / 1e9,
                            trimmed["entries"]))
        reclaimed = self.session.reclaim()
        if reclaimed["removed"]:
            self.events.note("reclaimed %.1f GB to keep the rig's checkouts within its %d%% share of the volume: "
                             "removed least recently used %s" % (reclaimed["freed_bytes"] / 1e9, SHARE * 100,
                                                                 reclaimed["removed"]))
            self.events.emit("evicted", removed=reclaimed["removed"], freed_bytes=reclaimed["freed_bytes"])

    def carry_out(self) -> dict:
        failed = None
        try:
            for claiming, ops in itertools.groupby(self.plan["ops"], lambda op: op["op"] == "checkout"):
                if claiming:
                    self._check_stop()
                    self.claim(ops)
                else:
                    for op in ops:
                        self._check_stop()
                        self.operate(op)
        except Failed as failure:
            failed = {"phase": self.events.phase, "detail": str(failure)}
            if isinstance(failure, Moved):
                failed["moved"] = True
        except Exception as error:  # the run's end is recorded whatever ends it
            failed = {"phase": self.events.phase, "detail": "agent: %s" % _fault(error)}
        try:
            if self.child is not None and not self.child.finished.is_set():
                self.child.kill()
            self.session.end_outputs()
        except Exception as error:
            if failed is None:
                failed = {"phase": self.events.phase, "detail": "agent: %s" % _fault(error)}
        finally:
            self.session.release_all()
        self.phases.append({"phase": self.events.phase,
                            "seconds": round(time.monotonic() - self._phase_started, 3)})
        ended = {"codes": self.codes, "phases": self.phases, "failed": failed}
        if self.skipped:
            ended["skipped"] = self.skipped
        staged = os.path.join(self.directory, ".%s.%d" % (ENDED, os.getpid()))
        with open(staged, "w") as stream:
            json.dump(ended, stream)
        os.replace(staged, os.path.join(self.directory, ENDED))
        self.events.emit("ended", **ended)
        return ended


def _failure_summary(lines: list) -> str:
    """Concise single-line failure reason from a failing job's tail output."""
    markers = ("internal load failure", "DispatchFailed", "panicked", "error:", "FAILED", "violated")
    for line in reversed(lines):
        if any(marker in line for marker in markers):
            return line[:240]
    for line in reversed(lines):
        if not line.startswith("magnitude-harness: event "):
            return line[:240]
    return ""


def _fault(error: Exception) -> str:
    """An unexpected exception as a run's failure records it: its type, its message (an
    `OSError`'s with the paths it names) and where it was raised, from `carry_out` down."""
    frames = traceback.extract_tb(error.__traceback__)
    return "%s: %s at %s" % (type(error).__name__, error, " > ".join(
        "%s:%d %s" % (os.path.basename(frame.filename), frame.lineno, frame.name) for frame in frames))


def invocation() -> list:
    """What runs this agent after the Python executable: the deployed host package's agent
    module (`PACKAGE magnitude_rig.host.agent`, the package a zip), or this file where it runs
    alone."""
    package = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return [package, MODULE] if os.path.isfile(package) else [os.path.abspath(__file__)]


def runner(arguments) -> int:
    """The detached runner `start` launches: owns the run until its plan ends."""
    user_tool_path()
    secrets = None
    if getattr(arguments, "secrets_stdin", False):
        raw = sys.stdin.read()
        if raw:
            secrets = json.loads(raw)
    current = Runner(Rig(arguments.root), arguments.run, secrets=secrets)
    for name in ("SIGTERM", "SIGINT"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), lambda signum, frame: current.stop(False))
    if hasattr(signal, MOVE_SIGNAL):
        signal.signal(getattr(signal, MOVE_SIGNAL), lambda signum, frame: current.stop(True))
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, signal.SIG_IGN)  # no connection's end ends the run
    staged = os.path.join(current.directory, ".%s.%d" % (RUNNER, os.getpid()))
    with open(staged, "w") as stream:
        json.dump({"pid": os.getpid(), "agent": invocation()}, stream)
    os.replace(staged, os.path.join(current.directory, RUNNER))
    current.carry_out()
    return 0


def start(arguments) -> int:
    """Hold the run's directory while its caller stages it (`STAGE_LOCK`, held until this
    process ends), and say so; then write the plan on stdin to it and start its runner
    detached, printing the runner's pid and agent once it owns the run, or on stderr why it
    does not. Stdin closed without a plan withdraws: nothing starts. Once a runner has owned
    the run (`RUNNER`), every later `start` of it prints that runner (`started`) and stages
    nothing, so a caller whose reply was lost follows the run it started."""
    rig = Rig(arguments.root)
    directory = rig.run(arguments.run)

    def hold():
        os.makedirs(directory, exist_ok=True)
        lock = FileLock(os.path.join(directory, STAGE_LOCK))
        if lock.try_acquire():
            _write_json(state, {"pid": os.getpid(), "waiting": True})
            return lock
        lock.close()
        # An earlier attempt holds it, which only its holder writes `state` for. One still
        # waiting for its plan is one its caller gave up, which this attempt retries: a silent
        # link loss would keep it waiting until the connection's keepalive ends it, hours
        # later. It is superseded. One starting the runner is waited for.
        with open(state) as stream:
            earlier = json.load(stream)
        if earlier["waiting"]:
            try:
                os.kill(earlier["pid"], signal.SIGTERM)
            except ProcessLookupError:
                pass  # ending already
        return None

    state = os.path.join(directory, STAGE_STATE)
    staging = rig.guarded(hold)  # kept open, so held, until this process ends
    while staging is None:  # an earlier attempt's, until it ends
        time.sleep(POLL_SECONDS)
        staging = rig.guarded(hold)
    started = os.path.join(directory, RUNNER)
    if os.path.exists(started):  # an earlier attempt started its runner and its reply was lost
        with open(started) as stream:
            print(json.dumps({"started": json.load(stream)}), flush=True)
        return 0
    print(json.dumps({"staging": arguments.run}), flush=True)
    plan = sys.stdin.read()
    if not plan:
        return 0
    payload = json.loads(plan)
    secrets = payload.pop("secrets", None)
    # From here no later attempt supersedes this one: it starts the runner, or ends.
    rig.guarded(lambda: _write_json(state, {"pid": os.getpid(), "waiting": False}))
    with open(os.path.join(directory, PLAN), "w") as stream:
        json.dump(payload, stream)
    options = (
        {"creationflags": subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP}
        if _WINDOWS
        else {"start_new_session": True}
    )
    runner_argv = [sys.executable, *invocation(), "runner", "--root", arguments.root, "--run", arguments.run]
    has_secrets = isinstance(secrets, dict) and bool(secrets)
    if has_secrets:
        runner_argv.append("--secrets-stdin")
    with open(os.path.join(directory, RUNNER_LOG), "ab") as log:
        process = subprocess.Popen(
            runner_argv,
            cwd=arguments.root,
            stdin=subprocess.PIPE if has_secrets else subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            **options,
        )
    if has_secrets and process.stdin is not None:
        try:
            process.stdin.write(json.dumps(secrets).encode("utf-8"))
            process.stdin.close()
        except BrokenPipeError:
            pass
    path = os.path.join(directory, RUNNER)
    while not os.path.exists(path):
        if process.poll() is not None:
            with open(os.path.join(directory, RUNNER_LOG), errors="replace") as stream:
                print("the runner exited %d: %s" % (process.returncode, stream.read()[-2000:]), file=sys.stderr)
            return 1
        time.sleep(0.05)
    with open(path) as stream:
        print(stream.read())
    return 0


def follow(arguments) -> int:
    """Print the run's events after `--after`, as they are written, through `ended`; a runner
    gone without ending prints `vanished`. Output is printed only as it is written from now on:
    what came before is in its phase's log, which the caller fetches, so a caller following again
    after a lost connection reads at once how the run stands, over however slow a link."""
    directory = Rig(arguments.root).run(arguments.run)
    path = os.path.join(directory, EVENTS)
    position = 0
    live = False  # past the events written before this follow began
    while True:
        gone = not _owned(directory)  # read before the events, so none written before it is missed
        if os.path.exists(path):
            with open(path, "rb") as stream:
                stream.seek(position)
                while True:
                    line = _event_line(stream)
                    if line is None:
                        break
                    position = stream.tell()
                    event = json.loads(line)
                    if event["seq"] > arguments.after and (live or event["event"] != "output"):
                        sys.stdout.write(line)
                    if event["event"] == "ended":
                        sys.stdout.flush()
                        return 0
            sys.stdout.flush()
        live = True
        if gone:
            print(json.dumps({"seq": 0, "event": "vanished"}), flush=True)
            return 1
        time.sleep(POLL_SECONDS)


# The longest event line a follow reads whole. A runner of this version writes none longer (a
# logged line is bounded, `LINE_HEAD`); one of an earlier version may have written gigabytes on
# one line, which a follow holding it whole sat on, at 4 GB, for as long as it was followed.
EVENT_BYTES = 1 << 20
SEQ = re.compile(rb'^\{"seq": (\d+), "event": "output".*?"phase": "([^"]*)"')


def _event_line(stream):
    """The next whole event line from `stream` (binary), as text; None until one is written
    whole. A line longer than `EVENT_BYTES` (an output line of an earlier runner) is read through
    in pieces, never held, and stands as an output event saying how much was not forwarded."""
    start = stream.tell()
    head = stream.readline(EVENT_BYTES)
    if head.endswith(b"\n"):
        return head.decode("utf-8", "replace")
    if len(head) < EVENT_BYTES:
        stream.seek(start)
        return None  # still being written
    skipped = len(head)
    while True:
        piece = stream.readline(EVENT_BYTES)
        skipped += len(piece)
        if piece.endswith(b"\n"):
            break
        if len(piece) < EVENT_BYTES:
            stream.seek(start)
            return None  # still being written
    found = SEQ.match(head)
    if found is None:
        raise ValueError("an event line of %d bytes that is no output event" % skipped)
    return json.dumps({"seq": int(found.group(1)), "event": "output", "phase": found.group(2).decode(),
                       "stream": "stderr", "text": "agent: an output line of %d bytes not forwarded\n" % skipped}) + "\n"


def state(arguments) -> int:
    """Print how the run stands: `running` while its runner lives, `ended` once it recorded its
    end, `vanished` when its runner is gone without one (killed, or lost to a reboot), `absent`
    when its directory is gone too (pruned)."""
    directory = Rig(arguments.root).run(arguments.run)
    gone = not _owned(directory)  # read before the end, so an end written before it is seen
    if os.path.exists(os.path.join(directory, ENDED)):
        standing = "ended"
    elif not gone:
        standing = "running"
    elif os.path.isdir(directory):
        standing = "vanished"
    else:
        standing = "absent"
    print(json.dumps({"state": standing}))
    return 0


def stop(arguments) -> int:
    """Stop the run's runner: it ends its command, releases its holds and records the stop.
    Signalled only under the guard while it runs (it holds the run's lock and has recorded no
    end), so its pid is the runner's, never one the OS has since given another process. Prints
    whether the stop was delivered, and why not. With `--queued`, a stop to move it: the runner
    ends only while it has not been granted its build, judged by the runner itself
    (`Runner._stopping`), recording that it was stopped to move (`Moved`); a runner with no
    signal to handle (Windows) cannot, so none there is sent."""
    rig = Rig(arguments.root)
    directory = rig.run(arguments.run)

    def deliver():
        if not _owned(directory) or os.path.exists(os.path.join(directory, ENDED)):
            return "run %s is not running" % arguments.run
        if arguments.queued:
            if _WINDOWS:
                return "run %s: a stop here records no end, so it is not moved" % arguments.run
        with open(os.path.join(directory, RUNNER)) as stream:
            pid = json.load(stream)["pid"]
        if _WINDOWS:  # no signal to handle there: its process tree ends, and its locks with it
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            os.kill(pid, getattr(signal, MOVE_SIGNAL) if arguments.queued else signal.SIGTERM)
        return None

    reason = rig.guarded(deliver)
    print(json.dumps({"stopped": True} if reason is None else {"stopped": False, "reason": reason}))
    return 0


# Seconds `fetched` waits for a runner that has recorded its end to exit, releasing its run.
EXIT_SECONDS = 30.0


def fetched(arguments) -> int:
    """Remove an ended run's directory once its caller has fetched it. With `--wait`, a runner
    that has recorded its end (its caller may have followed it there) is waited for until it
    exits, `EXIT_SECONDS` at most; else, and any runner that has not, refuses at once."""
    rig = Rig(arguments.root)
    directory = rig.run(arguments.run)
    deadline = time.monotonic() + EXIT_SECONDS

    def remove():
        if _owned(directory):
            return "run %s is still running" % arguments.run
        shutil.rmtree(directory, ignore_errors=True)
        return None

    refusal = rig.guarded(remove)
    while (refusal is not None and arguments.wait and os.path.exists(os.path.join(directory, ENDED))
           and time.monotonic() < deadline):
        time.sleep(POLL_SECONDS)
        refusal = rig.guarded(remove)
    print(json.dumps({"removed": refusal is None, "reason": refusal}))
    return 0 if refusal is None else 1


def status(arguments) -> int:
    if not len(arguments.build) == len(arguments.tree) == len(arguments.source):
        raise SystemExit("status: one --tree and one --build for each --source")
    outputs = arguments.output
    if outputs and len(outputs) != len(arguments.source):
        raise SystemExit("status: one --output for each --source when given")
    env = json.loads(arguments.env)
    sides = [
        (src, tree, bld, out or None)
        for src, tree, bld, out in zip(
            arguments.source, arguments.tree, arguments.build,
            outputs if outputs else [""] * len(arguments.source),
        )
    ]
    if arguments.reuse:
        reuse = json.loads(arguments.reuse)
        if len(reuse) != len(sides):
            raise SystemExit("status: one reuse condition for each --source")
        sides = [(*side, *conditions) for side, conditions in zip(sides, reuse)]
    found = report(arguments.root, sides, arguments.ahead_of, env)
    print(json.dumps(dict(found, **capabilities(arguments.root, env))))
    return 0


def toolchain(env: dict | None = None) -> str:
    """The host's rustc identity (`rustc -vV`: version, commit-hash, LLVM version, host target
    triple), empty when rustc is absent."""
    merged = dict(os.environ)
    if env:
        merged.update(env)
    home = os.path.expanduser("~")
    cargo_bin = os.path.join(home, ".cargo", "bin")
    path_val = merged.get("PATH", "")
    if cargo_bin not in path_val.split(os.pathsep):
        merged["PATH"] = os.pathsep.join([cargo_bin, path_val]) if path_val else cargo_bin
    cache_key = (merged.get("PATH", ""), merged.get("RUSTUP_TOOLCHAIN", ""), merged.get("RUSTC", ""))
    if cache_key in _TOOLCHAIN_CACHE:
        return _TOOLCHAIN_CACHE[cache_key]
    rustc = merged.get("RUSTC") or shutil.which("rustc", path=merged["PATH"])
    if not rustc:
        _TOOLCHAIN_CACHE[cache_key] = ""
        return ""
    try:
        result = subprocess.run([rustc, "-vV"], env=merged, capture_output=True, text=True, timeout=10)
        value = result.stdout.strip() if result.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        value = ""
    _TOOLCHAIN_CACHE[cache_key] = value
    return value


def capabilities(root: str, env: dict) -> dict:
    """What the host can run now (`backends`; its step environment `env`, `~` expanded, may name
    a Vulkan driver of its own), whether `mrig setup` verified it (`ready`), and its rustc
    toolchain identity (`toolchain`)."""
    backends = ["cpu"]
    if sys.platform == "darwin" and platform.machine() == "arm64":
        backends.append("metal")
    if shutil.which("nvidia-smi") or os.path.exists("/dev/nvidiactl"):
        backends.append("cuda")
    icds = [p for p in env.get("VK_ICD_FILENAMES", "").split(os.pathsep) if p]
    icds += glob.glob("/usr/share/vulkan/icd.d/*.json") + glob.glob("/etc/vulkan/icd.d/*.json")
    if any(os.path.exists(p) for p in icds):
        backends.append("vulkan")
    return {
        "backends": backends,
        "ready": os.path.exists(os.path.join(root, "rig", "ready.json")),
        "toolchain": toolchain(env),
    }


def waiting_request(live: list, run: str):
    """The name of run `run`'s waiting request for a hold among the live entries; None while it
    waits for none. A session waits for one hold at a time; its request for room (`make_room`),
    which no hold's grant judges, may wait beside it and decides nothing here."""
    names = [e["entry"] for e in live if e.get("run") == run and e["state"] == "waiting" and e["kind"] != "room"]
    assert len(names) <= 1, "run %s waits for %d holds at once" % (run, len(names))
    return names[0] if names else None


def report(root: str, sides: list, ahead_of: str | None = None, env: dict | None = None) -> dict:
    """The host's live entries, each with the time its run is expected to take still and how far
    it is past its estimate (`remaining`, `over`), the wait of a new request of each kind behind
    the runs holding or queued for a conflicting hold (each once, by its `remaining`: `waits`),
    the build seconds each live run still owes (`building`); and, for a new run whose sides are
    `sides` (each a source, its tree and its build), the checkout each would claim now: one it
    would share (`shared`, with the seconds the build of its holders still owes, `owed`), or one
    with its warmth for that source (None: a cold build), the commit it last built
    and whether it keeps that build (`built`); and the bytes its build may add as measured here (`need`,
    None when unmeasured), the ranked options to reprice when a peer supplies the fallback
    (`choices`), each build's measurements here (`measured`), the largest build of any
    (`largest`), the slowest (`slowest`), the room its builds would find (`room`), and the
    volumes outside the rig root too full to run on, under the step environment `env`
    (`short_volumes`, which a step refuses on: `short`). Given
    `ahead_of`, a run queued here, the host as that run sees it: only the other runs' entries
    that come before its waiting request (`comes_before`), and, while it waits for none, every
    other run, as a request it entered now would come after all of them."""
    rig = Rig(root)

    def read():
        everything = rig.live()
        mine = None if ahead_of is None else waiting_request(everything, ahead_of)
        live = everything if ahead_of is None else [
            e for e in everything if e.get("run") != ahead_of and (mine is None or comes_before(e, mine))]
        # Every live run: those with entries, and those staged or claiming, which hold none yet
        # and so enter after any waiting request.
        directories = [rig.run(name) for name in _directories(os.path.join(root, "runs"))]
        live_runs = {e.get("run") for e in live} | (set() if mine is not None else {
            os.path.basename(d) for d in directories
            if not os.path.exists(os.path.join(d, ENDED)) and (_owned(d) or _owned(d, STAGE_LOCK))
        } - {ahead_of})
        free = [name for kind, name in _least_recent(root, live, set()) if kind == "checkouts"]
        pinned = set()
        checkouts, choices = checkout_choices(root, live, pinned, free, sides)
        runs = run_times(rig, live)
        return live, live_runs, checkouts, choices, runs, room(root, live, runs, free, pinned), free

    entries, live_runs, checkouts, choices, runs, budget, evictable = rig.guarded(read)
    now = time.time()
    seconds = slowest(rig.directory)
    holders = checkout_entries(entries)
    for found in checkouts:
        if found is not None and found["shared"]:
            found["owed"] = max(shared_owing(entries, entry, seconds, now) for entry in holders[found["name"]])
    waits = {}
    for kind in ("build", "device", "timed"):
        ahead = {e["run"] for e in entries if e.get("protocol") != PROTOCOL or conflicts(e["kind"], kind)}
        waits[kind] = sum(runs[run][0] for run in ahead)
    legacy = None
    device = FileLock(os.path.join(root, "lock"))
    if not any(e["kind"] in DEVICE_KINDS and e["state"] == "held" for e in entries):
        if not device.try_acquire():
            try:
                with open(os.path.join(root, "holder.json")) as stream:
                    legacy = json.load(stream)
            except FileNotFoundError:
                legacy = {}
    device.close()
    found = {
        "entries": [dict(_public(e), **dict(zip(("remaining", "over", "queued", "held"), runs[e["run"]])))
                    for e in entries],
        "waits": waits,
        "building": [owed for owed in (owing(entries, run, seconds, now) for run in live_runs) if owed > 0],
        "room": budget,
        "device_lock_held_elsewhere": legacy,
        "free_bytes": room_free(root),
        "short": short_volumes(root, env or {}),
        "checkouts": checkouts,
        "needs": [0] * len(sides),
        "measured": {entry_side[2]: _measured(rig.directory, entry_side[2]) for entry_side in sides},
        "largest": largest(rig.directory),
        "slowest": seconds,
        "max_builds": rig.max_builds,
    }
    found["choices"] = (found["room"]["available"], choices)
    price_checkouts(found, dict.fromkeys(found["measured"], found["largest"]))
    if None not in found["needs"] or not evictable:
        del found["choices"]
    return found


# The bytes each volume a run writes keeps free: the rig root's, whose room is what lies beyond
# it (`room_free`), and each other one (`short_volumes`). Below it, Metal's shader caches,
# temporary files and crash reports fail to write, and a Metal process dies of it silently, with
# no test failure.
SYSTEM_FLOOR = 5 << 30
DARWIN_USER_CACHE_DIR = 65538  # `confstr`'s `_CS_DARWIN_USER_CACHE_DIR`: where Metal caches


def short_volumes(root: str, env: dict) -> list[dict]:
    """The volumes a run writes on outside the rig root `root` that hold less than `SYSTEM_FLOOR`
    free, each by the first of its directories a run writes (`path`) and its free bytes: the
    temporary directory and Cargo home of `env` and, on macOS, the user's cache directory
    (where the system names one) and its crash reports. The rig root's own volume is never one:
    its floor is in its room (`room_free`), which its runs' builds and evictions keep."""
    paths = [env.get("TMPDIR") or os.environ.get("TMPDIR") or tempfile.gettempdir(), env.get("CARGO_HOME")]
    if sys.platform == "darwin":
        paths += [os.confstr(DARWIN_USER_CACHE_DIR), os.path.expanduser("~/Library/Logs/DiagnosticReports")]
    paths = [os.path.abspath(path) for path in paths if path]
    seen, found = {volume(root)[0]}, []
    for path in paths:
        device, free = volume(path)
        if device not in seen and free < SYSTEM_FLOOR:
            found.append({"path": path, "free_bytes": free})
        seen.add(device)
    return found


def volume(path: str) -> tuple[int, int]:
    """The volume `path` lies on, or would be made on, and its free bytes."""
    path = os.path.abspath(path)
    while not os.path.exists(path):  # the root always exists, so this ends
        path = os.path.dirname(path)
    return os.stat(path).st_dev, shutil.disk_usage(path).free


def room_free(root: str) -> int:
    """The bytes the rig root's volume holds free beyond `SYSTEM_FLOOR`, which its runs write
    there too: the room every build's need and eviction counts (`room`, `Session.evict`), below
    zero where the floor is not kept."""
    return volume(root)[1] - SYSTEM_FLOOR


def short_reason(short: list[dict]) -> str:
    """Why a host whose `short_volumes` are `short` runs nothing."""
    return "; ".join("%s has %.1f GB free, under the %.1f GB a run needs there (Cargo and Metal caches, temporary "
                     "files, crash reports)" % (found["path"], found["free_bytes"] / 1e9, SYSTEM_FLOOR / 1e9)
                     for found in short)


def run_times(rig, live):
    """Remaining, overrun, queued and held seconds per live run. Call guarded."""
    now = time.time()
    runs = {}
    for entry in live:
        run = entry["run"]
        if run not in runs:
            waited = _waited(rig, run) if entry.get("protocol") == PROTOCOL else {}
            queued, held = account(entry["started"], waited, now)
            estimate = entry["estimate"]
            runs[run] = (remaining(estimate, held), max(0.0, held - estimate), queued, held)
    return runs


def room(root: str, live: list, runs: dict, evictable, pinned, owner=None) -> dict:
    """The room a new run's builds would find (`evict`), by the time each live run is expected
    to take still (`runs`, by run): the bytes free and in the checkouts it may evict
    (`available`: all free slots before `price_checkouts` reserves the ones it will claim), what
    the live checkouts' builds still owe (`owed`), and, the first ending first, each
    live checkout's run's end with the bytes that frees and the debt it ends (`ending`: each is
    evictable unless pinned by this request). From the recorded sizes and needs, measuring nothing."""
    base = os.path.join(root, "checkouts")
    fallback = (largest(os.path.join(root, "rig"))
                if any("build" in entry and "need" not in entry for entry in live) else 0)
    held = checkout_entries(live)
    size = lambda name: _recorded(os.path.join(base, name, "size"))
    debts = {name: max(owed(entry, fallback) for entry in entries) for name, entries in held.items()}
    ending = []
    for name, entries in held.items():
        # Our earlier sides still owe their builds. A shared checkout stays
        # pinned when its original holders finish, but their build debt ends.
        other = [e for e in entries if e["run"] != owner]
        if other:
            ending.append([max(runs[e["run"]][0] for e in other), 0 if name in pinned else size(name), debts[name]])
    return {
        "available": room_free(root) + sum(size(name) for name in evictable),
        "owed": sum(debts.values()),
        "ending": sorted(ending),
    }


def owing(live: list, run: str, unpriced: float, now: float) -> float:
    """The build seconds live run `run` still owes the host: what its caller priced each build
    of a checkout it holds whose build is owed at (`unpriced` for an entry of another version,
    and once while it has no entry: it is still staged, or claiming its first checkout), less
    how long it has built the side it is building."""
    entries = [e for e in live if e.get("run") == run]
    checkouts = [e for e in entries if e["kind"].startswith("checkout:")]
    owed = float(sum(e.get("seconds", unpriced) for e in checkouts if "build" in e) if entries else unpriced)
    building = [e for e in entries if e["kind"] == "build" and e["state"] == "held"]
    if owed == 0 or not building:
        return owed
    since = max(datetime.fromisoformat(e["changed"]).timestamp()
                for e in building + [c for c in checkouts if "build" not in c])
    return max(0.0, owed - (now - since))


def shared_owing(live: list, entry: dict, unpriced: float, now: float) -> float:
    """The seconds a run sharing checkout entry `entry`'s checkout waits on its holder's build
    of it: none once that build has ended; else what its holder still owes the host
    (`owing`), but never more than that one build's price, since its holder's other builds are
    not its."""
    if "build" not in entry:
        return 0.0
    return min(entry["seconds"], owing(live, entry["run"], unpriced, now))


def _clear(path: str) -> None:
    """Remove whatever is at `path`: a real directory with its contents, or a file or link."""
    if os.path.isdir(path) and not os.path.islink(path):
        shutil.rmtree(path)
    elif os.path.lexists(path):
        os.remove(path)


def install(arguments) -> int:
    """Make --to equal --from in content: the staged tree is the manifest.

    A file is written only when its bytes differ from the one there (to a temporary file in its
    directory, then replaced, with the staged mode), and a link only when its target differs;
    a file with the same bytes is left as it is, its mode corrected in place. Its time is then
    when its content last changed here, never the staged copy's: tools that decide by file time
    (cargo) rebuild exactly what changed, in either direction, since a file whose content went
    back to older bytes still reads as changed. Files, links and directories --from does not
    have are removed."""
    source, target = arguments.source, arguments.target
    present = set()
    written = removed = 0
    for current, directories, files in os.walk(source, onerror=_raise):
        relative = os.path.relpath(current, source)
        into = os.path.normpath(os.path.join(target, relative))
        if not (os.path.isdir(into) and not os.path.islink(into)):
            _clear(into)
            os.makedirs(into)
        links = [d for d in directories if os.path.islink(os.path.join(current, d))]
        directories[:] = [d for d in directories if d not in links]
        present.update(os.path.normpath(os.path.join(relative, d)) for d in directories)
        for name in files + links:
            present.add(os.path.normpath(os.path.join(relative, name)))
            origin, destination = os.path.join(current, name), os.path.join(into, name)
            staged = os.path.join(into, ".%s.%d.install" % (name, os.getpid()))
            if os.path.islink(origin):
                pointer = os.readlink(origin)
                if os.path.islink(destination) and os.readlink(destination) == pointer:
                    continue
                os.symlink(pointer, staged)
            else:
                mode = os.stat(origin).st_mode & 0o7777
                if os.path.isfile(destination) and not os.path.islink(destination) \
                        and filecmp.cmp(origin, destination, shallow=False):
                    if os.stat(destination).st_mode & 0o7777 != mode:
                        os.chmod(destination, mode)
                    continue
                shutil.copyfile(origin, staged)
                os.chmod(staged, mode)
            if os.path.isdir(destination) and not os.path.islink(destination):
                shutil.rmtree(destination)
            os.replace(staged, destination)
            written += 1
    for current, directories, files in os.walk(target, topdown=False):
        relative = os.path.relpath(current, target)
        for name in files + directories:
            if os.path.normpath(os.path.join(relative, name)) not in present:
                _clear(os.path.join(current, name))
                removed += 1
    print(json.dumps({"written": written, "removed": removed}))
    return 0


def _raise(error: OSError) -> None:
    raise error


def main() -> int:
    parser = argparse.ArgumentParser(prog="magnitude-rig-agent")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, handler in (("start", start), ("runner", runner), ("follow", follow), ("state", state),
                          ("stop", stop), ("fetched", fetched)):
        command = commands.add_parser(name)
        command.add_argument("--root", required=True)
        command.add_argument("--run", required=True)
        command.set_defaults(handler=handler)
        if name == "runner":
            command.add_argument("--secrets-stdin", action="store_true",
                                 help="read ephemeral step secrets as JSON from stdin (never persisted)")
        if name == "follow":
            command.add_argument("--after", type=int, default=0)
        if name == "fetched":
            command.add_argument("--wait", action="store_true", help="for a runner that has recorded its end to exit")
        if name == "stop":
            command.add_argument("--queued", action="store_true",
                                 help="to move the run: it ends only while it has not been granted its build")
    command = commands.add_parser("status")
    command.add_argument("--root", required=True)
    command.add_argument("--source", action="append", default=[])
    command.add_argument("--tree", action="append", default=[], help="each --source's tree (`engine.tree_key`)")
    command.add_argument("--build", action="append", default=[], help="each --source's build (`engine.build_key`)")
    command.add_argument("--reuse", help="JSON pairs of required executables and skip paths per side")
    command.add_argument("--output", action="append", default=[], help="each --source's output cache key (`engine.output_key`)")
    command.add_argument("--ahead-of", help="a run queued here: report only what is ahead of it")
    command.add_argument("--env", default="{}", help="the host's step environment (JSON, `~` expanded)")
    command.set_defaults(handler=status)
    command = commands.add_parser("install")
    command.add_argument("--from", dest="source", required=True)
    command.add_argument("--to", dest="target", required=True)
    command.set_defaults(handler=install)
    arguments = parser.parse_args()
    return arguments.handler(arguments)


if __name__ == "__main__":
    sys.exit(main())
