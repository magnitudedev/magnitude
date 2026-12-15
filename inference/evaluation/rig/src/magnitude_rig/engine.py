"""Running one request on the rig: placement, then a plan the host carries out on its own.

A request names its backend, the hosts it may run on and its work on any one of them: its
sides (each a source with its build steps), the device hold its jobs need (`device`, `timed`
or none) and the jobs themselves, in the order they run. The work is planned for each
candidate host from that host's facts (an instrument may refuse a host whose fact it needs is
not recorded), and placement takes the candidate where its jobs would start earliest: after its
own build (priced by the host's measured builds of it, `build_seconds`), slowed by every build it
would share the host's CPU with, once the host has disk room for its builds (by their measured
sizes, `room_wait`), and after the holds its jobs wait behind (`place`). A request may derive its
estimate from that start on the host placed (`Request.estimate`). On the host it picks, the caller first stages each side's source
into the run's own `<root>/runs/<run id>/stage-<label>/src` and the request's files into its `inputs` (`sync.py`),
taking no host hold: only the agent's hold on the run's directory, which keeps eviction from it
until the runner owns it, and which a stop before the start withdraws. The run's runner
(`host/agent.py`) then depends on nothing off the host: its only waits are on host holds. It:

1. claims a checkout for each side: the one live runs of the side's tree and build hold, which
   it shares (its install skipped, its build fresh once theirs ends), else the warmest no live
   run holds, its alone until its build ends (its jobs end, for a side a job of which reads the
   checkout: `Step.checkout`; `host/agent.py`), and the side's build output; evicts least
   recently used checkouts and gone runs until every checkout building on the host can add the
   most a build has added there (the run fails before it builds when they cannot), and installs
   the side's stage into the checkout's `src`;
2. under a build hold: installs the recording rustc wrapper, runs the build steps with the
   checkout's target, writes the build provenance of every cargo-built executable the
   side's jobs name and every test executable its build produced, and withdraws every other one of the target it cannot tie to the side's
   source (a job never runs an executable its sources did not produce), trims the checkout's
   target to the units its kept builds reference, records what the build added to the checkout,
   completes the side's build output (its tree, environment and executables) and releases the
   checkout unless a job of the side reads it, and removes least recently used unheld
   checkouts until the rig's are within its share of the volume. From then on the steps of a
   side that released its checkout read its output (`{src}`, `{target}`, `{venv}`), and
   `{checkout}`, which another tree may be building in, is no longer theirs to name;
3. under the models hold: acquires the request's model into the host's model store, or, for a
   run that needs only its headers, exports the catalog's headers (each component's exact
   header, sparse at the file's full size, so it opens as the model with zero weights);
4. under the device hold (after the thermal gate when timed): runs each job, recorded with the
   host's facts and thermal trace, into `<root>/runs/<run id>/<job>/`.

The caller turns the request into that plan, every token filled, starts the runner with it and
follows the runner's events: it mirrors each phase's output into `results/<run id>/logs/<phase>.log` and keeps the run's phase and what it
waits behind. A lost connection loses nothing: the runner goes on, and the caller follows again
from the last event it saw, after a backoff, for as long as it takes (output from then on: what
it missed comes with the logs it fetches). The runner releases every hold as it ends. The caller
then fetches what the run's answer reads (`sync.fetch_answer`) into the repository's results
store (`store.py`: the main checkout's `inference/evaluation/results/<run id>/`), records it and
is answered. Only then, the run no longer in flight, does it fetch the rest (`sync.fetch`), which
no answer waits for, and the runner's agent removes the directory from the host (`complete`).
Each step is kept where the next command finds it (the host's end, the results' record and
exit code, the launched record), so a run whose caller died at any step is taken up from there:
answered by the next `mrig` command and fetched whole by a `mrig fetch` it starts (`collect`).

Holds are taken in that order and build and models are released before the device hold is
requested, so runs never wait on each other in a cycle (`host/agent.py`).

Every phase's time is kept in `rig.json` beside the results, with every `mrig wait` on the run
and its justification. On SIGUSR1 the caller writes what it knows now (its phases, what it
waits behind, its last output, the device's state) to `report.txt` in its results: what its
caller shows when the run passes its estimate (`results.follow`).

Tokens `{src}`, `{target}` (the side's: in its checkout, or in its build output once it releases
the checkout), `{venv}` (the side's environment, in its build output), `{checkout}` (the side's,
which its runner names as it claims it, until it is released), `{output}` (the side's build
output), `{root}`, `{models}`, `{python}`, `{artifacts}`, `{catalog}` (where the run acquires headers: the header export of
the acquiring side's catalog, `catalog_key`), `{engine_cache}` (the
host's engine cache, laid out as the service's cache root: `{engine_cache}/kernels` is the
kernel cache every checkout shares, valid by its content-addressed keys), `{runs}` (the run's
directory, holding every job's), `{inputs}` (the request's files), `{run_dir}` and
`{build_file}` (the job's) are replaced with host paths in build steps, job steps and their
environments.
"""

import dataclasses
import getpass
import json
import math
import hashlib
import os
import shlex
import shutil
import signal
import socket
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path

from . import sources, state, store, sync
from .connection import (
    AGENT, CommandFailed, HostError, HostRun, HostUnavailable, Remote, _ssh, cache_connection,
    connect, host_status, run_state,
)
from .host.agent import ENDED, NOTE, SAME, compiler_variable, price_checkouts, room_budgets, short_reason
from .host.gate import GateSettings
from .host.provenance import SCHEMA as PROVENANCE_SCHEMA, WRAPPER
from .hosts import HostConfig, Hosts
from .sources import Source

# In each run's results (`store.results()`): what the run's process printed, its exit code once it has one, its
# latest report, and every wait on it.
TRANSCRIPT, CODE, REPORT, WAITS = "mrig.out", "mrig.code", "report.txt", "waits.jsonl"
CATALOG_TOOL = "{target}/release/magnitude-service-catalog-tool"
COMPILER = "RUSTC_WORKSPACE_WRAPPER"  # cargo keys workspace units by this path
OUTER_COMPILER = "RUSTC_WRAPPER"  # cargo also routes registry crates through the same shim for sccache
GATE = GateSettings()
MAKE = "import os, sys; [os.makedirs(p, exist_ok=True) for p in sys.argv[1:]]"
WRITE = "import os, sys; p = sys.argv[1]; os.makedirs(os.path.dirname(p), exist_ok=True); open(p, 'w').write(sys.stdin.read())"
# Reconnecting after a lost connection: the first wait, doubling to the longest. A link that
# drops for a minute is followed again within the minute it returns, and an unreachable host
# costs one ssh attempt a minute.
BACKOFF_FIRST, BACKOFF_LONGEST = 5.0, 60.0


@dataclass(frozen=True)
class Step:
    name: str
    argv: tuple[str, ...]
    env: tuple[tuple[str, str], ...] = ()
    # A job that reads its model from storage, not from pages an earlier load cached: its
    # `{artifacts}` name the model's files as `host/fresh.py` gives them.
    fresh: bool = False
    # A host path whose existence makes the step needless: the host skips it there.
    unless: str | None = None
    # A job that reads its side's checkout (cargo building or running from its source and
    # target): the side keeps the checkout until its jobs end, rather than releasing it as its
    # build ends.
    checkout: bool = False


CATALOG_BUILD = Step("catalog tool", ("cargo", "build", "--release", "-p", "magnitude-service-catalog-tool"))
CATALOG_SIDE = "_catalog"
# A header export's index, written last: the export is whole once it exists.
EXPORTED = "{catalog}/headers/index.json"
# What a header export is of (`magnitude_artifacts::catalog_headers`): the catalog's models, its lock and the
# pinned artifacts beside it, the source files `{catalog}` is keyed by.
CATALOG_INPUTS = ("catalog/models.json", "catalog/models.lock.json", "engine/artifacts/src/catalog_headers.rs")


def catalog_key(source: Source) -> str:
    """The key of `source`'s header export: a digest of the files it is exported from, so each
    source reads an export of its own catalog, and a host keeps it for every run of that catalog."""
    digest = hashlib.sha256()
    for path in CATALOG_INPUTS:
        digest.update(path.encode() + b"\0" + (source.directory / path).read_bytes() + b"\0")
    return digest.hexdigest()[:16]


@dataclass(frozen=True)
class Side:
    label: str
    source: Source
    builds: tuple[Step, ...]


@dataclass(frozen=True)
class Job:
    side: str  # the label of the side whose build it runs
    name: str  # its run directory under the run's
    step: Step
    stop_side_on_failure: bool = False  # skip remaining jobs of this side once one fails
    requires: tuple[str, ...] = ()  # prerequisite job names that must exit 0 for this job to run


@dataclass(frozen=True)
class Weights:
    """A catalog model's files, acquired (downloaded only where missing) as `{artifacts}`, and,
    with `headers`, the catalog's header export as `{catalog}`: what a service opens its catalog
    from."""

    model: str
    headers: bool = False


@dataclass(frozen=True)
class Headers:
    """The catalog's exact headers, exported to `{catalog}` (its header bundle and `headers/`),
    and, for a model, its acquisition object over them as `{artifacts}`: the model opens with
    zero weights, nothing of them downloaded."""

    model: str | None  # None: the catalog's headers alone


@dataclass(frozen=True)
class Work:
    """What a request runs on the host it is placed on."""

    sides: tuple[Side, ...]
    jobs: tuple[Job, ...] = ()
    device: str | None = None  # "device" or "timed" for the jobs; None runs them under build
    acquires: Weights | Headers | None = None  # what the jobs read of the catalog
    files: tuple[Path, ...] = ()  # local files the jobs read, as `{inputs}/<name>`


# Each side's build provenance in its run's results (`host/provenance.py`).
PROVENANCE = "provenance-{side}.json"
TESTS = "tests-{side}.json"  # a side's test executables, as its build's runner writes them


class Refused(Exception):
    """Why a request's work cannot be planned for a host: a fact of it the plan reads is not
    recorded."""


@dataclass(frozen=True)
class Request:
    instrument: str
    purpose: str
    # Seconds, the caller's; or derived once placed: from the host's alias and the seconds until
    # the run's jobs would start there (`_start`: its queues and its build).
    estimate: float | Callable[[str, float], float]
    backend: str
    # Its work on a host (by alias), planned from that host's facts once it is a candidate;
    # raises Refused for a host it cannot be planned for.
    work: Callable[[str], Work]
    host: str | None = None  # a host or pool; None places by backend among every ready host


@dataclass
class Outcome:
    run_id: str
    host: str
    results: Path
    codes: dict[str, int]  # job name -> exit code
    phases: list[dict] = field(default_factory=list)
    estimate: float | None = None  # the run's seconds as placed, when recorded
    skipped: dict[str, str] = field(default_factory=dict)  # skipped job name -> reason


class SourceChanged(Exception):
    """A source changed while the run staged it: what was sent is not what its tree key names."""


class RunFailed(Exception):
    def __init__(self, phase: str, detail: str, outcome: Outcome):
        super().__init__(f"{phase}: {detail}")
        self.phase, self.detail, self.outcome = phase, detail, outcome


def new_run_id(instrument: str) -> str:
    return f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{instrument}-{os.urandom(3).hex()}"


def who(tree: Path) -> str:
    """The holder as other sessions see it: the coding-agent session, the worktree its run was
    staged from (`Source.tree`), the user."""
    session = state.agent_session()
    names = [f"session:{session}"] if session else []
    return " ".join([*names, tree.name, f"{getpass.getuser()}@{socket.gethostname()}"])


def duration(seconds: float) -> str:
    seconds = round(seconds)
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m"


# Placement ---------------------------------------------------------------------------------


def build_steps(work: Work, side: Side) -> tuple[Step, ...]:
    """The steps `side`'s build runs: its own alone. Model/header acquisition builds the catalog
    tool as its own separate artifact (`CATALOG_SIDE`), so `base` and `candidate` always share
    the exact same `build_key` and output cache."""
    return side.builds


def _cargo_profile(step: Step) -> str | None:
    if step.argv[:2] not in (("cargo", "test"), ("cargo", "build"), ("cargo", "check"), ("cargo", "clippy")):
        return None
    profile = "test" if step.argv[1] == "test" else "dev"
    for i, arg in enumerate(step.argv[2:], 2):
        if arg == "--":
            break
        if arg == "--release" or (arg.startswith("-") and not arg.startswith("--")
                                  and arg[1:].lstrip("vq").startswith("r")):
            return "release"
        if arg == "--profile":
            profile = step.argv[i + 1] if i + 1 < len(step.argv) else ""
        elif arg.startswith("--profile="):
            profile = arg.partition("=")[2]
    return profile


def _build_layout(step: Step, remote_env: dict[str, str] | None) -> dict[str, str]:
    """Canonicalize release compilation only. Jobs, including tests run directly
    by Cargo, must see the real host and its devices."""
    layout = (remote_env or {}).get("MAGNITUDE_BUILD_LAYOUT")
    if not layout or _cargo_profile(step) != "release":
        return {}
    cargo = step.argv[:step.argv.index("--")] if "--" in step.argv else step.argv
    if cargo[1] == "build" or (cargo[1] == "test" and "--no-run" in cargo):
        return {"build_layout": layout}
    return {}


def _incremental_profile(step: Step, remote_env: dict[str, str] | None) -> dict[str, str]:
    """Use rustc's workspace cache only for development builds in a checkout.
    Profile settings leave registry dependencies cacheable. A global
    CARGO_INCREMENTAL=1 makes older sccache reject even those dependencies.
    """
    profile = _cargo_profile(step)
    if profile not in ("dev", "test"):
        return {}
    explicit = {**(remote_env or {}), **dict(step.env)}
    if "CARGO_INCREMENTAL" in explicit:
        return {}
    key = f"CARGO_PROFILE_{profile.upper()}_INCREMENTAL"
    return {key: explicit.get(key, explicit.get("CARGO_PROFILE_DEV_INCREMENTAL", "true"))}


def tree_key(source: sources.Source) -> str:
    """Checkout affinity and recorded build identity, bound to the actual mirrored inputs."""
    identity = source.identity
    rust, tools = source.rust_tree_key, source.tools_key
    if rust is None and source.directory is not None:
        # Synthetic fixtures have mutable directories and a fixed dummy identity.
        rust, tools = sources.manifest_keys(source.directory, source.paths, identity.commit)
    inputs = [source.key, identity.commit, identity.dirty_digest, rust, tools]
    return hashlib.sha256(json.dumps(inputs).encode()).hexdigest()[:16]


def _compiler_env(env: dict[str, str] | None) -> list[list[str]]:
    """Compiler-affecting environment entries from a host's `remote.env`, canonicalized."""
    if not env:
        return []
    return sorted(
        [name, value]
        for name, value in env.items()
        if compiler_variable(name) or name.startswith(("CARGO_", "SEISMIC_"))
        or name in ("MAGNITUDE_MOLD", "MAGNITUDE_SOURCE_ROOT")
    )


def build_key(work: Work, side: Side, remote_env: dict[str, str] | None = None) -> str:
    """What `side`'s build is, as the hosts measure builds' sizes and reuse build outputs: its
    steps' commands, canonicalized `step.env`, and `unless` condition (tokens unfilled), plus any
    compiler-affecting `remote.env` (`RUSTFLAGS`, `CARGO_*`, `SEISMIC_*`, toolchain/SDK vars), so
    a build-env change never silently reuses a stale binary."""
    steps = [
        {
            "argv": list(step.argv),
            **_build_layout(step, remote_env),
            "env": sorted([name, value] for name, value in
                          {**_incremental_profile(step, remote_env), **dict(step.env)}.items()),
            **({"unless": step.unless} if step.unless is not None else {}),
        }
        for step in build_steps(work, side)
    ]
    payload = {"steps": steps, "remote_env": _compiler_env(remote_env), "wrapper": WRAPPER}
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()[:16]


def _is_rust_only_build(work: Work, side: Side) -> bool:
    """Whether `side`'s build is pure-Cargo and none of its jobs use `{venv}`, so non-harness
    pure-Python `evaluation/` overlay edits cannot affect its compiled binaries."""
    steps = build_steps(work, side)
    if not steps or not all(step.argv[:1] == ("cargo",) for step in steps):
        return False
    for job in work.jobs:
        if job.side == side.label:
            if any("{venv}" in text for text in (*job.step.argv, *(value for _, value in job.step.env))):
                return False
    return True


def output_tree_key(work: Work, side: Side) -> str:
    """Pure Cargo builds share identical workspace inputs across evaluation tool edits.
    All other builds, including synthetic sources, use the entire mirrored manifest."""
    if side.source.rust_tree_key is not None and _is_rust_only_build(work, side):
        return side.source.rust_tree_key
    return tree_key(side.source)


def output_key(work: Work, side: Side, remote: Remote) -> str:
    """Content-addressed cache key for `side`'s verified build output on `remote`: exact input
    tree + build steps & compiler env + target OS/arch + rustc toolchain + provenance schema."""
    in_key = output_tree_key(work, side)
    b_key = build_key(work, side, getattr(remote, "env", None))
    payload = {
        "input": in_key,
        "build": b_key,
        "system": getattr(remote, "system", ""),
        "machine": getattr(remote, "machine", ""),
        "toolchain": getattr(remote, "toolchain", ""),
        "provenance": PROVENANCE_SCHEMA,
    }
    digest = hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()[:16]
    return f"{in_key}-{digest}"


def _catalog_side(work: Work) -> Side | None:
    """The separate catalog-tool side for a run that acquires weights or headers; None when the
    work acquires nothing."""
    if work.acquires is None or not work.sides:
        return None
    headers = isinstance(work.acquires, Headers)
    step = dataclasses.replace(CATALOG_BUILD, unless=EXPORTED) if headers else CATALOG_BUILD
    return Side(CATALOG_SIDE, work.sides[0].source, (step,))


def _all_sides(work: Work) -> tuple[Side, ...]:
    catalog = _catalog_side(work)
    return (*work.sides, catalog) if catalog is not None else work.sides


@dataclass(frozen=True)
class Candidate:
    remote: Remote
    status: dict
    work: Work  # the request's work planned for this host
    # Each build's bytes where a host has measured none (`fallbacks`), by `build_key`.
    fallbacks: dict[str, int]
    room_wait: float | None  # seconds until its builds have room (`room_wait`); None: never
    builds: tuple[float, ...]  # each side's build's seconds here (`build_seconds`)
    catalog_seconds: float = 0.0  # catalog tool build seconds on a cache miss (0 when cached/unused)


def room_wait(room: dict, need: int) -> float | None:
    """Seconds until builds needing `need` bytes have room on a host whose agent reports `room`
    (`host/agent.py`, `room`): at once when what is available covers every owed build and them;
    else once enough live runs have ended, the first ending first, for their checkouts to; None
    when even all of them would not."""
    return next((ends for ends, available in room_budgets(room) if available >= need), None)


def platform(remote: Remote) -> tuple[str, str]:
    """What a build's size and time depend on beside its steps: the host's OS and architecture
    (one `cargo check` builds other targets on macOS than on Linux)."""
    return remote.system, remote.machine


def fallbacks(statuses: list[tuple[Work, dict]] | list[tuple[Work, dict, dict[str, str] | None]]) -> dict[str, int]:
    """Each build's bytes for a host that has measured none, from hosts of its platform
    (`platform`): the largest size of that build any of them measured, else the largest of any
    build, else nothing measured, 0."""
    entries = [(entry[0], entry[1], entry[2] if len(entry) == 3 else None) for entry in statuses]
    keys = {build_key(work, side, remote_env) for work, _, remote_env in entries for side in _all_sides(work)}
    anything = max((status["largest"] for _, status, _ in entries), default=0)
    measured = lambda key: [status["measured"][key]["size"] for _, status, _ in entries
                            if "size" in status["measured"].get(key, {})]
    return {key: max(measured(key), default=anything) for key in keys}


def platform_fallbacks(probed: list[tuple[Remote, dict, Work]]) -> dict[tuple[str, str], dict[str, int]]:
    """`fallbacks` for each platform among the probed hosts (each its remote, status and work),
    from its own hosts alone: another platform builds other targets, so its sizes say nothing."""
    platforms = {platform(remote) for remote, _, _ in probed}
    return {found: fallbacks([(work, status, getattr(remote, "env", None)) for remote, status, work in probed if platform(remote) == found])
            for found in platforms}


def _incremental(built: bool, start: str | None, commit: str) -> bool:
    """Whether a build of `commit` in a checkout that last built `start` (None: from a cold
    target) is incremental: the checkout has built that build (`built`) at an ancestor."""
    return built and start is not None and sources.descends(commit, start)


def _build_seconds_for(status: dict, checkout: dict | None, key: str, commit: str, others: list[dict]) -> float:
    if checkout is not None and checkout.get("cached"):
        return 0.0
    if checkout is not None and checkout["shared"]:
        return checkout["owed"]
    incremental = checkout is not None and _incremental(checkout["built"], checkout["commit"], commit)

    def measured(found: dict, wanted: bool) -> list[float]:
        return [build["seconds"] for build in found["measured"].get(key, {}).get("builds", [])
                if _incremental(build["built"], build["from"], build["to"]) == wanted]

    for wanted in (True, False) if incremental else (False,):
        if here := measured(status, wanted):
            return here[-1]
        if elsewhere := [seconds for found in others for seconds in measured(found, wanted)]:
            return max(elsewhere)
    return status["slowest"]


def build_seconds(status: dict, index: int, key: str, commit: str, others: list[dict]) -> float:
    """The seconds side `index`'s build (`key`, of `commit`) should take on the host whose agent
    reports `status`: what the build of the live runs whose checkout it would share still owes
    (it finds every unit fresh after it); incremental when the checkout it would claim has built
    it at an ancestor of `commit`, else cold; priced by the latest build of that class of it on this host, else the
    slowest of that class on the other candidates of its platform (`others`, their statuses); an incremental one
    unmeasured anywhere as a cold one; else the slowest build of any on this host (the agent's
    prior while none is measured)."""
    return _build_seconds_for(status, status["checkouts"][index], key, commit, others)


# Each host this process has connected (`connect`: its platform probed, its host package
# deployed), kept while it reads: one that fails a read is connected again. What it can run and
# whether it is set up are read anew with its status (`host_status`).
_connected: dict[HostConfig, Remote] = {}


def _connection(config: HostConfig) -> Remote:
    remote = _connected.get(config)
    if remote is None:
        remote = _connected[config] = connect(config)
    return remote


def _candidates(request: Request, names: tuple, run_id: str) -> tuple[list[Candidate], list[str], set[str]]:
    """The hosts of `names` (their configurations) the request's work can be planned for, each
    with its status and the wait for room its builds' needs give it, a need this host has not
    measured taken from the others of its platform (`fallbacks`); why each other one that runs the backend
    was skipped; and those of them that could not be read, unlike those read and found unfit.
    Each host is read as run `run_id` sees it (`host_status`: what is ahead of it)."""

    def probe(config):
        try:
            remote = _connection(config)
        except HostError as error:
            return None, str(error), True
        try:
            work = request.work(config.alias)
        except Refused as refused:
            return None, f"{config.alias}: {refused}", False
        try:
            remote_env = getattr(remote, "env", None)
            plan = Plan(request, work, remote, run_id, {}, ())
            sides = [
                (side.source.key, tree_key(side.source), build_key(work, side, remote_env),
                 None if plan.keeps(side) else output_key(work, side, remote), *_reuse(plan, side))
                for side in _all_sides(work)
            ]
            status = host_status(remote, sides, run_id)
        except HostError as error:
            _connected.pop(config, None)
            return None, f"{config.alias}: {error}", True
        if request.backend not in status["backends"]:
            return None, None, False
        if not status["ready"]:
            return None, f"{config.alias}: not set up (`mrig setup {config.alias}`)", False
        if not remote.builds and any(build_steps(work, side) for side in work.sides):
            return None, f"{config.alias}: builds disabled (`builds: false` in hosts.json)", False
        if status["short"]:  # its steps refuse to run (`agent.short_volumes`)
            return None, f"{config.alias}: {short_reason(status['short'])}", False
        return (remote, status, work), None, False

    with ThreadPoolExecutor(max_workers=8) as pool:
        found = list(pool.map(probe, names))
    probed = [c for c, _, _ in found if c is not None]
    skipped = [reason for _, reason, _ in found if reason]
    unreadable = {config.alias for config, (_, _, failed) in zip(names, found, strict=True) if failed}
    alike = lambda remote: [(found, work) for other, found, work in probed if platform(other) == platform(remote)]
    known = platform_fallbacks(probed)

    def candidate(remote: Remote, status: dict, work: Work) -> Candidate:
        own = known[platform(remote)]
        price_checkouts(status, own)
        catalog = _catalog_side(work)
        if catalog is not None:
            status["catalog_checkout"] = status["checkouts"].pop()
            status["catalog_need"] = status["needs"].pop()
        remote_env = getattr(remote, "env", None)
        need = sum(own[build_key(work, side, remote_env)] if measured is None else measured
                   for side, measured in zip(work.sides, status["needs"], strict=True))
        others = [found for found, _ in alike(remote) if found is not status]
        builds = tuple(build_seconds(status, index, build_key(work, side, remote_env), side.source.identity.commit, others)
                       for index, side in enumerate(work.sides))
        catalog_seconds = 0.0
        if catalog is not None:
            cat_key = build_key(work, catalog, remote_env)
            cat_need = status.get("catalog_need")
            need += own[cat_key] if cat_need is None else cat_need
            catalog_seconds = _build_seconds_for(
                status, status.get("catalog_checkout"), cat_key, catalog.source.identity.commit, others
            )
        return Candidate(remote, status, work, own, room_wait(status["room"], need), builds, catalog_seconds)

    return [candidate(*each) for each in probed], skipped, unreadable


def _start(candidate: Candidate) -> float:
    """Seconds until the run's jobs would start on this host. Its build starts once the host
    has room for it (`Candidate.room_wait`: never, when even the live runs' ending would not
    make it, which ranks it after every host that can fit it) and
    the timed holds ahead of it end, and shares the CPU with every build the host's live runs
    still owe: sharing it equally, each of those delays it by as much of its own as it builds
    alongside it. Its jobs then start once that build ends and the runs their kind waits behind
    (holding or queued for a conflicting hold) have ended, each by the time it is expected to
    take still (`host/agent.py`: past its estimate, as long again as it has taken)."""
    status, kind = candidate.status, candidate.work.device or "build"
    if candidate.room_wait is None or kind != "build" and status["device_lock_held_elsewhere"] is not None:
        return float("inf")
    shared_wait = max(
        (b for b, c in zip(candidate.builds, status["checkouts"], strict=True) if c is not None and c["shared"]),
        default=0.0,
    )
    own_unshared = sum(
        b for b, c in zip(candidate.builds, status["checkouts"], strict=True) if not (c is not None and c["shared"])
    ) + candidate.catalog_seconds
    begins = max(candidate.room_wait, status["waits"]["build"])
    slots = status.get("max_builds", 1)
    if own_unshared > 0 and slots <= 0:
        return float("inf")
    if own_unshared > 0 and status["building"]:
        workers = [0.0] * max(1, slots)
        for owed in status["building"]:
            idx = workers.index(min(workers))
            workers[idx] += owed
        queue_wait = min(workers)
    else:
        queue_wait = 0.0
    built = begins + max(shared_wait, queue_wait + own_unshared)
    return max(built, status["waits"][kind])


def _warmth_rank(candidate: Candidate) -> tuple[int, int]:
    """How warm `candidate`'s checkouts are for `candidate.work`'s sides: `(worst_tier, distance)`,
    smaller is warmer.
    - Tier 0: already built this exact tree (or sharing a live build of it).
    - Tier 1: already built this build at an ancestor commit, ordered by commits behind.
    - Tier 2: already built this build at another commit (warm dependencies).
    - Tier 3: cold (no free checkout has built this build)."""
    worst, total_distance = 0, 0
    for side, checkout in zip(candidate.work.sides, candidate.status["checkouts"], strict=True):
        if checkout is not None and checkout.get("cached"):
            tier, dist = 0, 0
        elif checkout is None or not (checkout["shared"] or checkout["built"]):
            tier, dist = 3, 0
        elif checkout["shared"] or checkout.get("same_tree") or (
            checkout["commit"] == side.source.identity.commit and side.source.identity.dirty_digest is None
        ):
            tier, dist = 0, 0
        elif checkout["commit"] is not None and (behind := sources.distance(side.source.identity.commit, checkout["commit"])) is not None:
            tier, dist = 1, behind
        else:
            tier, dist = 2, 0
        worst = max(worst, tier)
        total_distance += dist
    return worst, total_distance


def _ranked(request: Request, hosts: Hosts, run_id: str) -> tuple[list[Candidate], set[str]]:
    """The candidates, preferring a capable idle host whose checkout already built the requested
    source (exact tree, then closest ancestor commit, then any warm build of the same steps) over
    a cold host; when no idle host is warm (or comparing hosts of equal warmth), earliest expected
    job start (`_start`) governs, breaking ties by a hash of `run_id` and alias so simultaneous
    runs spread across equal idle hosts; and the hosts that could not be read (`_candidates`)."""
    named = hosts.resolve(request.host) if request.host else tuple(hosts.host(a) for a in hosts.known())
    candidates, skipped, unreadable = _candidates(request, named, run_id)
    if not candidates:
        where = request.host or "any host"
        detail = "; ".join(skipped) if skipped else f"none runs {request.backend}"
        raise HostError(f"no {request.backend} host among {where}: {detail}")

    def key(candidate: Candidate):
        start = _start(candidate)
        warmth = _warmth_rank(candidate)
        idle_warm = _idle(candidate) and warmth[0] < 3
        return (
            not math.isfinite(start),
            0 if idle_warm else 1,
            warmth if idle_warm else (3, 0),
            start,
            warmth,
            hashlib.sha256(f"{run_id} {candidate.remote.alias}".encode()).digest(),
        )

    ranked = sorted(candidates, key=key)
    return ranked, unreadable


def place(request: Request, hosts: Hosts, run_id: str) -> Candidate:
    """The candidate where the run's jobs would start earliest (`_ranked`)."""
    return _ranked(request, hosts, run_id)[0][0]


# Seconds a queued run must gain by moving: its source staged again, its runner stopped and started.
MOVE_MARGIN = 120.0


def replaced(request: Request, hosts: Hosts, run_id: str, here: str) -> Candidate | None:
    """Where run `run_id`, queued on host `here` for a hold, goes instead: the candidate where
    its jobs would now start earliest, when that is earlier than they would start on `here` (as
    the run sees it, `host_status`: behind what is ahead of it) by `MOVE_MARGIN`; else None. A
    `here` that cannot be read keeps it; one read and no longer a candidate (its policy, or the
    run's pins) never starts them."""
    ranked, unreadable = _ranked(request, hosts, run_id)
    if here in unreadable:
        return None
    best = ranked[0]
    stays = next((_start(c) for c in ranked if c.remote.alias == here), float("inf"))
    return best if best.remote.alias != here and _start(best) + MOVE_MARGIN < stays else None


def placed_estimate(request: Request, candidate: Candidate) -> float:
    """The request's estimate on the candidate placed: the caller's, or derived from the
    seconds until its jobs would start there (`_start`); a host that never would (its room
    never made, its device held outside mrig: the run fails or waits for what no estimate
    knows) counts its builds alone."""
    if not callable(request.estimate):
        return request.estimate
    start = _start(candidate)
    return request.estimate(
        candidate.remote.alias,
        start if math.isfinite(start) else sum(candidate.builds) + candidate.catalog_seconds,
    )


def _idle(candidate: Candidate) -> bool:
    """Whether nothing is live on the candidate's host (no hold or request, no build owed, no
    device lock held outside mrig) and it has room for the run's build."""
    status = candidate.status
    return (not status["entries"] and not status["building"] and status["device_lock_held_elsewhere"] is None
            and candidate.room_wait == 0)


def idle_elsewhere(request: Request, hosts: Hosts, candidate: Candidate, run_id: str) -> list[str]:
    """When `--host` placed the run on a host that is not idle, the hosts outside what it names
    that could run the request and are idle (`_idle`): the run still goes where it is pinned, and
    is placed again within what `--host` names only (`replaced`)."""
    if request.host is None or _idle(candidate):
        return []
    pinned = {config.alias for config in hosts.resolve(request.host)}
    others = tuple(hosts.host(alias) for alias in hosts.known() if alias not in pinned)
    return [found.remote.alias for found in _candidates(request, others, run_id)[0] if _idle(found)]


def against_estimate(entry: dict) -> str:
    """How a reported entry's run stands against its estimate, which is of its held time, its
    queued time beside it (`host.agent.account`)."""
    estimate = duration(entry["estimate"])
    queued = f"queued {duration(entry['queued'])}, " if entry["queued"] >= 1 else ""
    if entry["over"] > 0:
        return f"{queued}{duration(entry['over'])} past its {estimate} estimate"
    return f"{queued}{duration(entry['remaining'])} left of its {estimate} estimate"


def _holders(status: dict) -> str:
    """The runs ahead on the host: each hold, and each request queued for one, with how its run
    stands against its estimate."""
    entries = [e for e in status["entries"] if not e["kind"].startswith("checkout:")]
    shown = []
    for entry in entries:
        queued = "" if entry["state"] == "held" else "queued "
        purpose = f" \"{entry['purpose']}\"" if entry.get("purpose") else ""
        shown.append(f"{queued}{entry['kind']} {entry.get('run')}{purpose}, {against_estimate(entry)}")
    if status["device_lock_held_elsewhere"] is not None:
        legacy = status["device_lock_held_elsewhere"]
        shown.append(f"device held outside mrig by {legacy.get('who', 'another tool')}")
    return "holders: " + ("; ".join(shown) if shown else "none")


def _room(status: dict) -> str:
    """The host's room as placement counted it: free, and the rig's own to reclaim (the unheld
    checkouts its builds would evict, `host/agent.py`)."""
    reclaimable = status["room"]["available"] - status["free_bytes"]
    return (f"room {status['free_bytes'] / 1e9:.1f} GB free beyond the volume's floor + {reclaimable / 1e9:.1f} GB "
            "of the rig's own to reclaim")


def _describe_target(found: dict | None) -> str:
    if found is None:
        return "no free checkout (cold build)"
    if found.get("cached"):
        return f"cached output {found['output']} (reuses verified build)"
    if found["shared"]:
        return f"checkout {found['name']}, shared with the live runs of this tree and build (builds once)"
    if found["warmth"] == SAME:
        return f"checkout {found['name']}, last built from this source"
    built = found["source"] or "a source it did not record"
    return f"checkout {found['name']}, last built from {built} (rebuilds what differs)"


def launch_line(request: Request, candidate: Candidate, idle: list[str]) -> str:
    """The run's start line; `idle`, the idle hosts its `--host` passed over (`idle_elsewhere`)."""
    status, checkouts = candidate.status, candidate.status["checkouts"]
    if len(checkouts) > 1 and len(checkouts) == len(candidate.work.sides):
        target = "; ".join(
            f"{side.label}: {_describe_target(found)}"
            for side, found in zip(candidate.work.sides, checkouts, strict=True)
        )
    else:
        target = _describe_target(checkouts[0])
    staged = ", ".join(f"{side.label} {side.source.described()} from {side.source.tree}" for side in candidate.work.sides)
    return (
        f"mrig {request.instrument} · {request.backend} → {candidate.remote.alias} · staging {staged} · "
        f"estimate {duration(request.estimate)} · {_holders(status)} · target: {target} · {_room(status)}"
        + (f" · pinned by --host {request.host} to a busy host while {', '.join(idle)} "
           f"{'is' if len(idle) == 1 else 'are'} idle" if idle else "")
    )


# The plan ----------------------------------------------------------------------------------


class Plan:
    """The run's operations on its host, every token filled (`host/agent.py`)."""

    def __init__(self, request: Request, work: Work, remote: Remote, run_id: str, fallbacks: dict[str, int],
                 builds: tuple[float, ...], catalog_seconds: float = 0.0):
        self.request, self.work, self.remote, self.run_id = request, work, remote, run_id
        self.fallbacks = fallbacks  # `Candidate.fallbacks`
        self.builds = builds  # `Candidate.builds`
        self.catalog_seconds = catalog_seconds  # `Candidate.catalog_seconds`
        # The header export the run acquires (`{catalog}`), of a run that acquires headers.
        exports = isinstance(work.acquires, Headers) or (isinstance(work.acquires, Weights) and work.acquires.headers)
        self.catalog = catalog_key(work.sides[0].source) if exports else None
        self.ops: list[dict] = []
        self.released: set[str] = set()  # the sides whose checkout is released: their later steps read its output

    @staticmethod
    def checkout(side: Side) -> str:
        """The side's checkout, which the runner names once it claims it."""
        return "{checkout:%s}" % side.label

    @staticmethod
    def output(side: Side) -> str:
        """The side's build output, which the runner names once it claims the checkout: the tree
        and what its build produced, which no later build changes (`host/agent.py`)."""
        return "{output:%s}" % side.label

    def base(self, side: Side) -> str:
        """Where the side's steps find its tree: its checkout until it is released, then its output."""
        return self.output(side) if side.label in self.released else self.checkout(side)

    def keeps(self, side: Side) -> bool:
        """Whether the side keeps its checkout until its jobs end: a job of it reads the checkout."""
        return any(job.step.checkout for job in self.work.jobs if job.side == side.label)

    def stage(self, side: Side) -> str:
        """Where the caller stages the side's source (as `<stage>/src`) before the run starts."""
        return self.remote.path("runs", self.run_id, f"{sync.STAGE}{side.label}")

    def tokens(self, side: Side, job: Job | None) -> dict[str, str]:
        base = self.base(side)
        run_root = self.remote.path("runs", self.run_id)
        tokens = {
            "src": f"{base}/src",
            "target": f"{base}/target",
            "venv": f"{self.output(side)}/venv",  # its build syncs it there, from the checkout's source
            "output": self.output(side),
            "root": self.remote.root,
            "models": self.remote.models,
            "python": self.remote.python,
            "artifacts": f"{run_root}/artifacts.json",
            "engine_cache": self.remote.path("cache", "engine"),
            "runs": run_root,
            "inputs": f"{run_root}/{sync.RUN_INPUTS}",
        }
        if side.label not in self.released:
            tokens["checkout"] = base
        if self.catalog is not None:
            tokens["catalog"] = self.remote.path("catalog-headers", self.catalog)
        if job is not None:
            tokens["run_dir"] = f"{run_root}/{job.name}"
            tokens["build_file"] = f"{run_root}/{job.name}/build.json"
        return tokens

    def environment(self, step: Step, tokens: dict[str, str], *, build: bool = False) -> dict[str, str]:
        """The step's environment: cargo's target and the recording wrapper only while the side
        holds its checkout (an output is never built in)."""
        profile = _incremental_profile(step, self.remote.env) if build else {}
        cargo = {
            "CARGO_TARGET_DIR": tokens["target"],
            "MAGNITUDE_SOURCE_ROOT": f"{tokens['checkout']}/src",
            COMPILER: f"{tokens['checkout']}/{WRAPPER}",
            OUTER_COMPILER: f"{tokens['checkout']}/{WRAPPER}",
            **profile,
        } if "checkout" in tokens else {}
        return {
            **cargo,
            "UV_CACHE_DIR": f"{self.remote.root}/cache/uv",
            "UV_PROJECT_ENVIRONMENT": tokens["venv"],
            "PIP_CACHE_DIR": f"{self.remote.root}/cache/pip",
            "HF_HUB_CACHE": f"{self.remote.models}/hub",
            **self.remote.env,
            **{name: _fill(value, tokens) for name, value in step.env},
        }


    def add(self, op: str, **fields) -> None:
        self.ops.append({"op": op, **fields})

    def phase(self, phase: str) -> None:
        self.add("phase", phase=phase)

    def step(self, side: Side, argv: list[str], env: dict[str, str], *, housekeeping: bool = False,
             **fields) -> None:
        """A step run from the side's source root, or, for host housekeeping (which may precede
        that root), from the host's root."""
        cwd = self.remote.root if housekeeping else f"{self.base(side)}/src"
        self.add("run", argv=argv, cwd=cwd, env=env, **fields)

    def to_json(self) -> dict:
        request = self.request
        return {
            "info": {"who": who(self.work.sides[0].source.tree), "purpose": request.purpose,
                     "estimate": request.estimate},
            "ops": self.ops,
        }


def host_module(remote: Remote, *arguments: str) -> tuple[list[str], dict[str, str]]:
    """A host command (`magnitude_rig.host`) and its environment: always from this controller's
    own host package, deployed to the host when it connected (`connection.py`), never from the
    tree a run measures, so the controller and every host step speak one protocol whatever
    tree is built. The package is on PYTHONPATH for what the command starts (a job's host
    modules)."""
    return remote.host("magnitude_rig.host", *arguments), {"PYTHONPATH": remote.package,
                                                          "PYTHONDONTWRITEBYTECODE": "1"}


def _fill(text: str, tokens: dict[str, str]) -> str:
    for token, value in tokens.items():
        text = text.replace("{" + token + "}", value)
    return text


def _substitute(argv: tuple[str, ...], tokens: dict[str, str]) -> list[str]:
    return [_fill(argument, tokens) for argument in argv]


def _refuse_checkout(step: Step) -> None:
    """Refuse to plan a job that names the checkout of a side that releases it as its build ends:
    another tree may be building there when it runs (`Step.checkout` keeps it)."""
    if any("{checkout}" in text for text in (*step.argv, *(value for _, value in step.env))):
        raise ValueError(f"job {step.name!r} names {{checkout}}, which its side releases as its build "
                         "ends: mark it Step(checkout=True)")


def _texts(plan: Plan, side: Side) -> list[str]:
    """The side's job texts with host paths, which name the executables to prove."""
    texts = []
    for job in plan.work.jobs:
        if job.side == side.label:
            tokens = plan.tokens(side, job)
            texts += _substitute(job.step.argv, tokens)
            texts += [_fill(value, tokens) for _, value in job.step.env]
    return texts


def _required_executables(plan: Plan, side: Side, extra_texts: tuple[str, ...] = ()) -> list[str]:
    """Relative paths under `target/` of every cargo-built executable (`<profile>/<name>`,
    `<profile>/examples/<name>`, or `<triple>/<profile>/<name>`) named by `side`'s jobs (or
    `extra_texts`), verified against `<output>/target/` and `provenance.json` before a cache hit."""
    prefixes = (f"{plan.checkout(side)}/target/", f"{plan.output(side)}/target/")
    found: dict[str, None] = {}
    for text in (*_texts(plan, side), *extra_texts):
        try:
            words = shlex.split(text)
        except ValueError:
            words = []
        for part in (text, *words):
            candidate = part.rsplit("=", 1)[-1]
            for prefix in prefixes:
                if candidate.startswith(prefix):
                    rel = candidate[len(prefix):].strip("/")
                    if "/" in rel:
                        found[rel] = None
    return list(found)


def _reuse(plan: Plan, side: Side) -> tuple[list[str], str | None]:
    """The same output and header checks for placement and actual reservation."""
    if side.label == CATALOG_SIDE:
        tokens = plan.tokens(side, None)
        unless = _fill(EXPORTED, tokens) if isinstance(plan.work.acquires, Headers) else None
        return _required_executables(plan, side, (_fill(CATALOG_TOOL, tokens),)), unless
    return _required_executables(plan, side), None


def _claim(plan: Plan, side: Side) -> None:
    """Claim all siblings before eviction can reclaim a slot needed by a later side."""
    remote = plan.remote
    build = build_key(plan.work, side, getattr(remote, "env", None))
    seconds = plan.catalog_seconds if side.label == CATALOG_SIDE else plan.builds[plan.work.sides.index(side)]
    required, unless = _reuse(plan, side)
    checkout_fields: dict = {
        "side": side.label,
        "source": side.source.key,
        "tree": tree_key(side.source),
        "build": build,
        "output": output_key(plan.work, side, remote),
        "fallback": plan.fallbacks.get(build, 0),
        "commit": side.source.identity.commit,
        "seconds": seconds,
        "keeps": plan.keeps(side),
        "required": required,
    }
    if unless is not None:
        checkout_fields["unless"] = unless
    plan.add("checkout", **checkout_fields)


def _install(plan: Plan, side: Side, stage_side: Side | None = None) -> None:
    remote = plan.remote
    plan.phase(f"queue-install-{side.label}")
    plan.add("hold", kind="install", side=side.label)
    plan.phase(f"install-{side.label}")
    plan.add("evict", side=side.label, host=remote.alias)
    plan.step(side, remote.host(AGENT, "install", "--from", f"{plan.stage(stage_side or side)}/src",
                                "--to", f"{plan.checkout(side)}/src"), {}, housekeeping=True, install=side.label)
    plan.add("release", kind="install", side=side.label)


def _build(plan: Plan, side: Side, *, extra_texts: tuple[str, ...] = ()) -> None:
    plan.phase(f"build-{side.label}")
    argv, env = host_module(plan.remote, "compiler", "--root", plan.checkout(side))
    plan.step(side, argv, env, build_side=side.label)
    for step in build_steps(plan.work, side):
        tokens = plan.tokens(side, None)
        unless = {} if step.unless is None else {"unless": _fill(step.unless, tokens)}
        plan.step(side, _substitute(step.argv, tokens), plan.environment(step, tokens, build=True),
                  build_side=side.label, **_build_layout(step, plan.remote.env), **unless)
    tokens = plan.tokens(side, None)
    output = plan.remote.path("runs", plan.run_id, PROVENANCE.format(side=side.label))
    tests = plan.remote.path("runs", plan.run_id, TESTS.format(side=side.label))  # the runner writes it
    argv, env = host_module(plan.remote, "provenance", "--output", output, "--source", tokens["src"],
                                 "--target", tokens["target"], "--tests", tests, "--",
                                 *_texts(plan, side), *extra_texts)
    plan.step(side, argv, env, tests=tests, build_side=side.label)
    keeps = plan.keeps(side)
    plan.add("built", side=side.label, release=not keeps, provenance=output)
    if not keeps:
        plan.released.add(side.label)


def _prepare_and_build_catalog(plan: Plan) -> Side:
    """Build (or reuse from output cache) `CATALOG_BUILD` as its own separate artifact,
    decoupled from `work.sides[0]`'s `build_key` so a candidate-only cache hit promoted to
    acquiring side still hits its binary cache and only builds/reuses the catalog tool."""
    catalog_side = _catalog_side(plan.work)
    tool_path = _fill(CATALOG_TOOL, plan.tokens(catalog_side, None))
    _install(plan, catalog_side, plan.work.sides[0])
    plan.phase("queue-build-catalog")
    plan.add("hold", kind="build", side=catalog_side.label)
    _build(plan, catalog_side, extra_texts=(tool_path,))
    plan.add("release", kind="build", side=catalog_side.label)
    return catalog_side


def _acquire(plan: Plan, side: Side) -> None:
    plan.phase("queue-models")
    plan.add("hold", kind="models")
    plan.phase("models")
    tokens = plan.tokens(side, None)
    env = plan.environment(Step("models", ()), tokens)
    tool = _fill(CATALOG_TOOL, tokens)
    acquires, models = plan.work.acquires, plan.remote.models
    secret_env = ["HF_TOKEN"]
    if isinstance(acquires, Headers):
        plan.step(side, [tool, "headers", "--output", tokens["catalog"], "--model-store", models], env,
                  housekeeping=True, unless=_fill(EXPORTED, tokens), secret_env=secret_env)
        if acquires.model is not None:
            argv, module_env = host_module(
                plan.remote, "header-artifacts", "--export", f"{tokens['catalog']}/headers", "--model", acquires.model,
                "--output", tokens["artifacts"],
            )
            plan.step(side, argv, module_env, housekeeping=True)
    else:
        if acquires.headers:
            plan.step(side, [tool, "headers", "--output", tokens["catalog"], "--model-store", models], env,
                      housekeeping=True, unless=_fill(EXPORTED, tokens), secret_env=secret_env)
        plan.step(side, [tool, "acquire", "--model", acquires.model, "--model-store", models], env,
                  housekeeping=True, stdout_to=tokens["artifacts"], secret_env=secret_env)
    plan.add("release", kind="models")


def _jobs(plan: Plan) -> None:
    work = plan.work
    sides = {side.label: side for side in work.sides}
    if work.device is not None:
        plan.phase(f"queue-{work.device}")
        plan.add("hold", kind=work.device)
    elif work.jobs:  # host work that needs no device still never runs during a measurement
        plan.phase("queue-build")
        plan.add("hold", kind="build")
    if work.device == "timed":
        plan.phase("gate")
        side = work.sides[0]
        settings = [
            argument
            for name, value in vars(replace(GATE, temperatures=plan.remote.temperatures)).items()
            for argument in (f"--{name.replace('_', '-')}", str(value))
        ]
        argv, env = host_module(plan.remote, "gate", "--log", plan.remote.path("runs", plan.run_id, "thermal-gate.jsonl"), *settings)
        plan.step(side, argv, env)
    for job in work.jobs:
        side = sides[job.side]
        if side.label in plan.released:
            _refuse_checkout(job.step)
        plan.phase(f"job-{job.name}")
        tokens = plan.tokens(side, job)
        guards: dict = {}
        if job.stop_side_on_failure:
            guards["stop_side"] = job.side
        if job.requires:
            guards["requires"] = list(job.requires)
        plan.step(side, [plan.remote.python, "-c", WRITE, tokens["build_file"]], {}, housekeeping=True,
                  input=json.dumps(side.source.identity.to_json(), indent=2), **guards)
        if job.step.fresh:
            fresh = f"{tokens['run_dir']}/artifacts.json"
            argv, _ = host_module(
                plan.remote, "fresh", "--artifacts", tokens["artifacts"], "--output", fresh,
                "--clones", f"{tokens['runs']}/{sync.RUN_CLONES}/{job.name}", "--",
                *_substitute(job.step.argv, {**tokens, "artifacts": fresh}),
            )
        else:
            argv = _substitute(job.step.argv, tokens)
        # The job inherits `record`'s environment, the host package on PYTHONPATH among it, so a
        # job running a host module names none of its own.
        record, record_env = host_module(
            plan.remote, "record", "--run-dir", tokens["run_dir"], "--alias", plan.remote.alias, "--", *argv,
        )
        plan.step(side, record, {**plan.environment(job.step, tokens), **record_env}, job=job.name, **guards)


def plan_for(request: Request, candidate: Candidate, run_id: str) -> Plan:
    """Every operation the run's host carries out, in order."""
    work = candidate.work
    plan = Plan(request, work, candidate.remote, run_id, candidate.fallbacks, candidate.builds,
                candidate.catalog_seconds)
    for side in _all_sides(work):
        _claim(plan, side)
    for side in work.sides:
        _install(plan, side)
    side_labels = [side.label for side in work.sides]
    plan.phase("queue-build")
    plan.add("hold", kind="build", for_sides=side_labels)
    for side in work.sides:
        _build(plan, side)
    plan.add("release", kind="build", for_sides=side_labels)
    if work.acquires is not None:
        catalog_side = _prepare_and_build_catalog(plan)
        _acquire(plan, catalog_side)
    _jobs(plan)
    return plan


# Following ---------------------------------------------------------------------------------


class Logs:
    """Each phase's step output in `logs/<phase>.log` as the caller sees the runner write it (the
    fetch brings the host's whole copy), the caller's own notes in `logs/caller.log`, and the
    last line any step printed."""

    CALLER = "caller"

    def __init__(self, directory: Path):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self.last: tuple[float, str] | None = None
        self._lock = threading.Lock()

    def write(self, phase: str, stream: str, text: str) -> None:
        with self._lock, open(self.directory / f"{phase}.log", "a") as log:
            log.write(text if stream == "stdout" else f"[stderr] {text}")
        if text.strip() and not text.startswith(NOTE):
            self.last = (time.monotonic(), text.strip())

    def note(self, message: str) -> None:
        self.write(self.CALLER, "stdout", f"{NOTE}{message[:400]}\n")


class Run:
    """One run as its caller follows it: the runner's events mirrored into the results."""

    def __init__(self, request: Request, candidate: Candidate, run_id: str, results: Path,
                 announce: Callable[[str], None]):
        self.request = request
        self.announce = announce  # where the run's own lines go: its caller's output
        self.remote = candidate.remote
        self.checkouts = candidate.status["checkouts"]  # what each side would claim, at placement
        self.run_id = run_id
        self.results = results
        self.logs = Logs(results / "logs")
        self.started = time.monotonic()
        self.phase = "connect"
        self.phase_started = self.started
        self.phases: list[dict] = []  # as seen here, for the report
        self.state = state.RunState(
            run_id,
            {
                "instrument": request.instrument,
                "purpose": request.purpose,
                "estimate": request.estimate,
                "host": self.remote.alias,
                "results": str(results),
                "started": time.time(),
                "phase": self.phase,
            },
        )
        self.host: HostRun | None = None
        self.plan_sent = False  # whether a start of the run may have reached the host with its plan
        self.sequence = 0  # the last event followed
        self.built = False  # whether it has entered its build, as its caller saw: from then on it is not placed again
        # Where it goes once its runner ends stopped to move (`stopped_to_move`): the candidate
        # the last stop it was sent to move was for.
        self.destination: Candidate | None = None
        self.carried = 0.0  # seconds it queued on the hosts it left
        self.stacks: list[str] = []  # each process asked for its stacks: where they go, and why
        self._stop: threading.Event | None = None
        self._host_lost = threading.Event()
        self.host_lost_reason: str | None = None

    def enter(self, phase: str) -> None:
        now = time.monotonic()
        self.phases.append({"phase": self.phase, "seconds": round(now - self.phase_started, 3)})
        self.phase, self.phase_started = phase, now
        self.built = self.built or phase.startswith("build-")
        self.state.update(phase=phase, phase_started=time.time(), waiting_behind=None)

    def note(self, message: str) -> None:
        self.logs.note(f"{self.phase}: {message}")

    @property
    def queued(self) -> bool:
        """Whether the run waits for a hold before its build is granted, as its caller last saw
        it: only what decides whether it is placed again (`_replace_when`); its runner judges a
        stop to move against its own grant (`agent.Runner._stopping`)."""
        return self.phase.startswith("queue-") and not self.built

    def relocate(self, candidate: Candidate, request: Request) -> None:
        """The run, its runner stopped while it queued, goes on to `candidate` as `request`
        (placed there): nothing of the host it left is kept, its queued time is."""
        self.carried = state.account(self.state.value, time.time())[0]
        self.remote, self.checkouts, self.request = candidate.remote, candidate.status["checkouts"], request
        self.host, self.plan_sent, self.sequence, self.destination = None, False, 0, None
        self.state.update(host=self.remote.alias, estimate=request.estimate, waited=self.carried,
                          waiting_since=None)

    def receive(self, event: dict) -> None:
        """Mirror one runner event here."""
        self.sequence = event["seq"]
        kind = event["event"]
        if kind == "phase":
            self.enter(event["phase"])
        elif kind == "output":
            self.logs.write(event["phase"], event["stream"], event["text"])
        elif kind == "waiting":
            self.state.update(waiting_behind=", ".join(f"{b['kind']} {b.get('run')}" for b in event["blocking"]))
        elif kind == "evicted":  # the host reclaimed its own checkouts and gone runs for this run
            self.announce(f"mrig: {self.remote.alias}: evicted {', '.join(event['removed'])} "
                          f"({event['freed_bytes'] / 1e9:.1f} GB) to make room for this run's build")
        elif kind == "stacks":  # a job's process asked for its stacks: a hang captured, or none to ask
            if event["pid"] is None:
                where = f"none: no live process of the job reports its stacks ({event['reason']})"
                self.announce(f"mrig: {self.remote.alias}: {event['reason']}, but no live process of the job "
                              "reports its stacks (none registered, or none left)")
            else:
                where = f"{self.results / event['path']} ({event['reason']})"
                self.announce(f"mrig: {self.remote.alias}: process {event['pid']} reports its stacks to {where}")
            self.stacks.append(where)
        elif kind == "held":
            self.state.update(waiting_behind=None)
        elif kind == "queue":  # the host's account of its waits changed (`state.account`)
            self.state.update(waited=self.carried + event["waited"],
                              waiting_since=time.time() if event["waiting"] else None)

    def stage(self, plan: Plan, stop: threading.Event) -> None:
        """Put everything the run reads from here into its directory on the host, before it
        starts: each side's source in its stage (sending only what the checkout it would claim
        at placement lacks) and the request's files in its inputs, sent from their copy in its
        results, which the record hashes (they are never fetched back); no more once `stop` is
        set. A source that is no longer what it was read as once sent (`Source.current`) raises
        `SourceChanged`: its stage may hold bytes its tree key does not name."""
        work, sides = plan.work, plan.work.sides
        inputs = plan.tokens(sides[0], None)["inputs"]
        made = [f"{plan.stage(side)}/src" for side in sides] + ([inputs] if work.files else [])
        _retrying(self, "stage", lambda: _ssh(self.remote, self.remote.command([self.remote.python, "-c", MAKE, *made])[-1]),
                  stop)
        for side, found in zip(sides, self.checkouts):
            if stop.is_set():
                return
            started = time.monotonic()
            if found is None:
                alike = None
            elif found.get("cached"):
                alike = self.remote.path("outputs", found["output"], "src")
            else:
                alike = self.remote.path("checkouts", found["name"], "src")
            _retrying(self, "stage", lambda side=side, alike=alike: sync.push(
                self.remote, list(side.source.paths), side.source.directory, f"{plan.stage(side)}/src",
                alike=alike), stop)
            self.note(f"staged {len(side.source.paths)} files of {side.label} in {time.monotonic() - started:.1f} s")
        changed = [side.label for side in sides if not side.source.current()]
        if changed:
            raise SourceChanged(f"its {', '.join(changed)} source changed while it was staged: run it again")
        if work.files:
            local = self.results / sync.RUN_INPUTS
            local.mkdir(exist_ok=True)
            for path in work.files:
                shutil.copyfile(path, local / path.name)
            _retrying(self, "stage", lambda: sync.push(self.remote, [path.name for path in work.files], local, inputs),
                      stop)

    # the report

    def write_report(self) -> None:
        """Publish the latest run status atomically after sampling the device."""
        path = self.results / REPORT
        staged = path.with_name(f".{REPORT}.{os.getpid()}.{threading.get_ident()}")
        staged.write_text(self.report() + "\n")
        staged.replace(path)

    def report(self) -> str:
        device = self.device_facts()
        now = time.monotonic()
        phases = [*self.phases, {"phase": self.phase, "seconds": now - self.phase_started}]
        queued, held = state.account(self.state.value, time.time())
        lines = [
            (f"mrig: {self.request.instrument} {self.run_id} ({self.remote.alias}) at "
             f"{duration(held)} held (queued {duration(queued)} more), estimate {duration(self.request.estimate)}"),
            "  phases:       " + " · ".join(f"{p['phase']} {duration(p['seconds'])}" for p in phases),
        ]
        waiting = self.state.value.get("waiting_behind")
        if waiting:
            lines.append(f"  waiting:      behind {waiting}")
        if self.logs.last is not None:
            at, text = self.logs.last
            lines.append(f"  last output:  {duration(now - at)} ago, {text[:160]!r}")
        else:
            lines.append("  last output:  none yet")
        lines.append(f"  device:       {device}")
        lines += [f"  stacks:       {where}" for where in self.stacks]
        lines.append(f"  log:          {self.logs.directory / (self.phase + '.log')}")
        lines.append(f"  stop:         mrig stop {self.run_id}")
        return "\n".join(lines)

    def device_facts(self) -> str:
        argv, env = host_module(self.remote, "probe")
        line = shlex.join(["env", *(f"{k}={v}" for k, v in env.items()), *argv])
        try:
            reading = json.loads(_ssh(self.remote, line, timeout=30))
        except (HostError, ValueError) as error:
            return f"unavailable ({error})"
        utilization = ", ".join(f"{k} {v:.0f}%" for k, v in sorted(reading["utilization_pct"].items()))
        return utilization or f"no utilization reading ({reading['errors']})"


class Stopped(Exception):
    """The caller was stopped while the host was away, before anything of the run started."""


def _retrying(run: Run, what: str, action: Callable[[], object],
              abandon: threading.Event | None = None) -> object:
    """`action` until it reaches the host, after a lost connection backing off as it lasts; a
    failed command fails the run (`CommandFailed`). With `abandon`, for an action nothing
    started depends on, it ends once `abandon` is set (`Stopped`) rather than waiting for the
    host."""
    backoff = BACKOFF_FIRST
    while True:
        try:
            return action()
        except HostUnavailable as error:
            if abandon is not None and abandon.is_set():
                raise Stopped(f"{what}: {error}") from error
            run.note(f"{what} failed ({error}); again in {backoff:.0f} s")
            if abandon is not None and abandon.wait(backoff):
                raise Stopped(f"{what}: {error}") from error
            if abandon is None:
                time.sleep(backoff)
            backoff = min(2 * backoff, BACKOFF_LONGEST)


def _stop_when(run: Run, stop: threading.Event, followed: threading.Event) -> None:
    """Deliver the caller's stop to the runner, once asked; if the host cannot be reached,
    resolve the run locally as `host_lost` rather than stranding it forever. Nothing once the
    run has been followed to its end."""
    stop.wait()
    if followed.is_set():
        return
    try:
        run.host.stop()
    except HostUnavailable as error:
        run.host_lost_reason = str(error)
        run.note(f"stop failed ({error}); host unreachable, marking run {HOST_LOST}")
        run._host_lost.set()
        abort = getattr(run.host, "abort_follow", None)
        if abort is not None:
            abort()
        return
    except CommandFailed as error:
        run.note(f"stop command failed ({error})")
        return
    run.state.update(stopping=time.time())  # `mrig stop` waits for this


# Seconds between a queued run's placements again (`replaced`).
REPLACE_SECONDS = 30.0


def _replace_when(run: Run, request: Request, hosts: Hosts, followed: threading.Event) -> None:
    """While the run queues for its build slot, place it again every `REPLACE_SECONDS`
    (`replaced`, over `request` as asked): where it would start sooner, `run.destination`, its
    runner is stopped to move (`HostRun.stop`: its runner ends only if its build is not granted),
    through lost connections; whether it moves is its end's to say (`stopped_to_move`), never
    a reply's. Nothing once it has been granted its build or been followed to its end, nor on a
    Windows host, whose runner cannot record that it was stopped to move (`HostRun.stop`), nor
    once its source has changed since it was staged (`Source.current`), which its stage would
    find only after its runner had been stopped (`Run.stage`)."""
    if run.remote.windows:
        return
    while not followed.wait(REPLACE_SECONDS):
        if run.built:
            return
        if not run.queued:
            continue
        try:
            better = replaced(request, hosts, run.run_id, run.remote.alias)
        except HostError:
            continue  # no host could be read or take it: it stays where it is
        if better is None:
            continue
        if not all(side.source.current() for side in better.work.sides):
            run.note("not moved: its worktree has changed since it was staged, and it builds what it was staged as")
            return
        run.destination = better  # before the stop, which may end the runner even if its reply is lost
        try:
            if _retrying(run, "stop", lambda: run.host.stop(queued=True), followed)["stopped"]:
                return
        except Stopped:
            return  # followed to its end meanwhile, which says whether a stop sent moved it
        except CommandFailed as error:  # its end still says whether it moved
            run.note(f"stop to move it failed ({error}); placed again in {REPLACE_SECONDS:.0f} s")


def stopped_to_move(ended: dict) -> bool:
    """Whether the runner's end is a stop to move it (`stop --queued`)."""
    return ended["failed"] is not None and ended["failed"].get("moved", False)


def _follow(run: Run) -> dict:
    """Follow the runner to its end, through lost connections; its `ended` event. When a stop was
    requested and the host cannot be reached, returns a terminal `host_lost` end instead of
    retrying forever."""
    backoff = BACKOFF_FIRST
    while True:
        if run._host_lost.is_set():
            return _host_lost(run.phase, run.remote.alias, run.host_lost_reason or "host unreachable")
        try:
            for event in run.host.follow(run.sequence):
                backoff = BACKOFF_FIRST
                if event["event"] == "vanished":
                    return _vanished(run.phase, run.remote.alias)
                run.receive(event)
                if event["event"] == "ended":
                    return event
        except HostUnavailable as error:
            if run._host_lost.is_set() or (run._stop is not None and run._stop.is_set()):
                reason = run.host_lost_reason or str(error)
                run.host_lost_reason = reason
                return _host_lost(run.phase, run.remote.alias, reason)
            run.note(f"connection lost ({error}); following again in {backoff:.0f} s")
            if run._host_lost.wait(backoff):
                return _host_lost(run.phase, run.remote.alias, run.host_lost_reason or str(error))
            backoff = min(2 * backoff, BACKOFF_LONGEST)


def _announce(line: str) -> None:
    print(line, flush=True)


def execute(request: Request, run_id: str, *, hosts: Hosts | None = None,
            announce: Callable[[str], None] = _announce, command: tuple[str, ...] = ()) -> Outcome:
    """Run `request` as `run_id` to its end, fetch what its answer reads and return where its
    results are; raises RunFailed when a phase before the jobs fails (the jobs' own exit codes
    are the outcome's). The run stays in flight until its caller, answered, `complete`s it.
    SIGUSR1 writes the run's report meanwhile. `command` is the mrig command line that asked for
    the run, kept until it is fetched so a later command answers it (`collect`)."""
    results = store.results() / run_id
    current: list[Run] = []

    # Repeated requests while probing share one report. A device sample takes at
    # least a second, and each concurrent probe would otherwise fork another process.
    reporting = threading.Lock()

    def publish():
        try:
            _write_report(current, request, results)
        finally:
            reporting.release()

    def reported(signum, frame):
        if reporting.acquire(blocking=False):
            threading.Thread(target=publish, daemon=True).start()

    previous = signal.signal(signal.SIGUSR1, reported)
    try:
        return _execute(request, run_id, results, hosts or Hosts.load(), announce, current, command)
    finally:
        signal.signal(signal.SIGUSR1, previous)


def _write_report(current: list[Run], request: Request, results: Path) -> None:
    if current:
        current[0].write_report()
        return
    results.mkdir(parents=True, exist_ok=True)
    path = results / REPORT
    staged = path.with_name(f".{REPORT}.{os.getpid()}.{threading.get_ident()}")
    staged.write_text(f"mrig: {request.instrument} is still choosing its host\n")
    staged.replace(path)


def _read_token_file(path: Path) -> str | None:
    try:
        token = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return token or None


def _local_hf_token() -> str | None:
    """Resolve the caller's Hugging Face token using standard HF precedence, without logging it."""
    if os.environ.get("HF_HUB_DISABLE_IMPLICIT_TOKEN"):
        return None
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        token = os.environ.get(key, "").strip()
        if token:
            return token
    token_path = os.environ.get("HF_TOKEN_PATH", "").strip()
    if token_path:
        token = _read_token_file(Path(token_path))
        if token:
            return token
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        base = Path(hf_home)
    else:
        xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
        base = Path(xdg) / "huggingface" if xdg else Path.home() / ".cache" / "huggingface"
    return _read_token_file(base / "token")


def _launch(run: Run, plan: Plan, stop: threading.Event) -> HostRun | None:
    """Stage the run under the host's hold on its directory, then start it; None when stopped
    first, which withdraws the hold, so nothing starts. A run an earlier attempt started (its
    reply lost) is its runner's: followed, never staged again. Stopped while the host is away,
    before its plan was ever sent, it raises `Stopped`: nothing of it can have started."""
    if stop.is_set() and not run.plan_sent:
        raise Stopped("start: stopped before its plan was sent")
    with HostRun.staging(run.remote, run.run_id) as start:
        if isinstance(start, HostRun):
            return start
        run.stage(plan, stop)
        if stop.is_set():
            return None
        payload = plan.to_json()
        if plan.work.acquires is not None:
            token = _local_hf_token()
            if token is not None:
                payload = {**payload, "secrets": {"HF_TOKEN": token}}
        run.plan_sent = True  # from here a runner may own the run, whatever the reply
        return start(payload)


def _execute(request: Request, run_id: str, results: Path, hosts: Hosts,
             announce: Callable[[str], None], current: list[Run], command: tuple[str, ...]) -> Outcome:
    asked = request
    candidate = place(asked, hosts, run_id)
    request = dataclasses.replace(asked, estimate=placed_estimate(asked, candidate))
    announce(launch_line(request, candidate, idle_elsewhere(request, hosts, candidate, run_id)))
    run = Run(request, candidate, run_id, results, announce)
    current.append(run)
    stop = threading.Event()
    run._stop = stop
    # Stopping the caller stops the run: the runner ends its command and releases its holds.
    previous = signal.signal(signal.SIGTERM, lambda signum, frame: stop.set())
    cache = ExitStack()
    try:
        while True:
            selected = candidate
            if any(step.argv[:1] == ("cargo",) for side in _all_sides(candidate.work) for step in side.builds):
                remote = cache.enter_context(cache_connection(candidate.remote, run.note))
                selected = replace(candidate, remote=remote)
            plan = plan_for(run.request, selected, run_id)
            run.enter("stage")
            # A connection lost while staging loses the host's hold on the directory: stage again
            # under a new one; stopped meanwhile, before its plan was sent, nothing starts, nor
            # when its source changed while it was staged (a moved run too: it fails).
            unstarted = "stopped by mrig stop before it started"
            try:
                run.host = _retrying(run, "start", lambda: _launch(run, plan, stop))
            except Stopped:
                run.host = None
            except SourceChanged as changed:
                run.host, unstarted = None, str(changed)
            # The caller's phases: every one entered here, the last closing at the runner's first.
            caller = len(run.phases) + 1
            if run.host is None:
                ended = {"codes": {}, "phases": [], "failed": {"phase": run.phase, "detail": unstarted}}
                break
            state.Launched(run_id, run.remote.alias, run.host.agent, results, command).write()
            followed = threading.Event()
            threading.Thread(target=_stop_when, args=(run, stop, followed), daemon=True).start()
            replacing = threading.Thread(target=_replace_when, args=(run, asked, hosts, followed), daemon=True)
            replacing.start()
            ended = _follow(run)
            followed.set()  # the runner has ended, its holds released: no stop goes to its pid after it
            replacing.join()  # it sends no stop and sets no destination from here on
            cache.close()  # release the host before fetching results or moving
            if is_host_lost(ended):
                state.Launched.remove(run_id)
                break
            if not stopped_to_move(ended):
                run.enter("fetch")
                try:
                    _retrying(run, "fetch", lambda: sync.fetch_answer(run.remote, run.remote.path("runs", run_id), results),
                              stop)
                except Stopped as error:
                    ended = _host_lost("fetch", run.remote.alias, str(error))
                    state.Launched.remove(run_id)
                break
            # Stopped while it queued, to go where it starts sooner: what it left is removed.
            candidate, left = run.destination, run.host
            assert candidate is not None, "a runner stopped to move that no stop to move was sent"
            _retrying(run, "fetch", lambda: left.fetched(wait=True))  # its runner may not have exited yet
            state.Launched.remove(run_id)  # only once nothing of it is left there
            moved = dataclasses.replace(asked, estimate=placed_estimate(asked, candidate))
            announce(f"mrig: {run.remote.alias} → {candidate.remote.alias}: its jobs start sooner there; "
                     + launch_line(moved, candidate, []))
            run.relocate(candidate, moved)
    finally:
        signal.signal(signal.SIGTERM, previous)
        cache.close()
    outcome = Outcome(run_id, run.remote.alias, results, ended["codes"], estimate=run.request.estimate,
                      skipped=ended.get("skipped") or {})
    failed = ended["failed"]
    last = {"phase": run.phase, "seconds": round(time.monotonic() - run.phase_started, 3)}  # fetch, or stage
    outcome.phases = [*run.phases[:caller], *ended["phases"], last]
    record((run.request, candidate.work), run_id, run.remote.alias, outcome, failed)
    if is_host_lost(ended):
        state.RunState.remove(run_id)
    if failed is not None:
        raise RunFailed(failed["phase"], failed["detail"], outcome)
    return outcome


def waits(results: Path) -> list[dict]:
    """Every `mrig wait` on the run: when, the new estimate and why it was needed."""
    path = results / WAITS
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def record(placed: tuple[Request, Work] | None, run_id: str, host: str, outcome: Outcome,
           failed: dict | None) -> None:
    """The run's `rig.json`: what it was (the request and its work on its host, when its caller
    records it), where, each phase's time and how it ended."""
    entry = {
        "run": run_id,
        "seconds": round(sum(p["seconds"] for p in outcome.phases), 3),
        "phases": outcome.phases,
        "host": host,
        "codes": outcome.codes,
        "failed": failed,
        **({"skipped": outcome.skipped} if outcome.skipped else {}),
        "waits": waits(outcome.results),
        "inputs": {path.name: {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                               "bytes": path.stat().st_size}
                   for path in sorted((outcome.results / "inputs").glob("*")) if path.is_file()},
    }
    if placed is not None:
        request, work = placed
        entry.update({
            "instrument": request.instrument,
            "purpose": request.purpose,
            "estimate_seconds": request.estimate,
            "backend": request.backend,
            "sources": {
                side.label: {"name": side.source.name, "key": side.source.key, "branch": side.source.branch,
                             "tree": str(side.source.tree), "described": side.source.described(),
                             **side.source.identity.to_json()}
                for side in work.sides
            },
            "acquires": None if work.acquires is None else {
                "kind": type(work.acquires).__name__.lower(), "model": work.acquires.model,
            },
        })
    outcome.results.mkdir(parents=True, exist_ok=True)
    (outcome.results / "rig.json").write_text(json.dumps(entry, indent=2))


def complete(run_id: str, hosts: Hosts | None = None) -> None:
    """Close run `run_id`, which its caller has answered: it is no longer in flight, and the rest
    of its directory is fetched and removed from the host (`_fetch_rest`), unless a collector
    claimed it first and does that itself. A fetch that fails is reported on stderr and left for
    a later command."""
    with state.Launched.claim(run_id) as claimed:
        state.RunState.remove(run_id)
        if claimed:
            _owed(state.Launched.read(run_id), lambda launched: _fetch_rest(hosts or Hosts.load(), launched))


def collect(hosts: Hosts, answer: Callable[[dict], None], *, rest: bool) -> tuple[list[dict], list[dict]]:
    """Take up every run this machine launched whose caller is gone, from where it stopped: one
    unanswered whose runner no longer runs is fetched (what its answer reads), recorded from its
    own record of its end (or, its runner gone without one, as failed) and `answer`ed from its
    launched record (`_answer`); then, with `rest`, its rest is fetched and the host prunes it
    (`_fetch_rest`). The launched records of the runs it answered, and those of the answered runs
    whose rest it left to fetch. Each run is taken up by the one command holding its claim
    (`state.Launched.claim`); one whose step fails is reported on stderr and stays, on the host
    and here, for a later command, never failing this one."""
    answered, unfetched = [], []
    for launched in state.Launched.gone():
        with state.Launched.claim(launched["run"]) as claimed:
            if not claimed:
                continue  # another command is taking it up, or has
            results = Path(launched["results"])
            if not (results / CODE).exists():
                if not _owed(launched, lambda launched: _answer(hosts, launched, answer)):
                    continue  # still running, or left for a later command
                answered.append(launched)
            if rest:
                _owed(launched, lambda launched: _fetch_rest(hosts, launched))
            else:
                unfetched.append(launched)
    return answered, unfetched


def _owed(launched: dict, step: Callable[[dict], bool | None]) -> bool:
    """`step` of a launched run; whether it was taken. One its host fails (`HostError`) or whose
    answered command exits (`SystemExit`) is reported on stderr and left for a later command;
    anything else is a fault of the rig and raised."""
    try:
        return step(launched) is not False
    except (HostError, SystemExit) as error:
        print(f"mrig: taking up {launched['run']} from {launched['host']} failed, "
              f"left for a later command: {type(error).__name__}: {error}",
              file=sys.stderr, flush=True)
        return False


HOST_LOST = state.HOST_LOST


def _host_lost(phase: str, host: str, reason: str) -> dict:
    """The terminal end recorded for a run whose host could not be reached."""
    return {
        "codes": {},
        "phases": [],
        "failed": {
            "phase": phase,
            "state": HOST_LOST,
            "detail": f"host {host} unreachable ({reason})",
        },
    }


def is_host_lost(record_or_ended: dict | None) -> bool:
    """Whether a run record (`rig.json`) or ended event is a terminal `host_lost` failure."""
    if not isinstance(record_or_ended, dict):
        return False
    failed = record_or_ended.get("failed")
    return isinstance(failed, dict) and failed.get("state") == HOST_LOST


def mark_host_lost(run_id: str, host: str, results: Path, reason: str, *, phase: str = "stop") -> dict:
    """Resolve a run locally to terminal `host_lost` when its host cannot be reached: write its
    terminal `rig.json` (if not already written), record its failure transcript and exit code 1
    (if not already coded), and remove its live (`RunState`) and launched (`Launched`) records so
    it never appears as active or owed again."""
    failed = _host_lost(phase, host, reason)["failed"]
    results.mkdir(parents=True, exist_ok=True)
    if not (results / "rig.json").exists():
        outcome = Outcome(run_id, host, results, {})
        record(None, run_id, host, outcome, failed)
    if not (results / CODE).exists():
        with open(results / TRANSCRIPT, "a") as transcript:
            transcript.write(f"FAILED in {phase}: {failed['detail']}\n")
        staged = (results / CODE).with_name(f".{CODE}.{os.getpid()}")
        staged.write_text("1")
        staged.replace(results / CODE)
    state.RunState.remove(run_id)
    state.Launched.remove(run_id)
    return failed


def _vanished(phase: str, host: str) -> dict:
    """The end recorded for a run whose runner is gone without recording its own."""
    return {"codes": {}, "phases": [], "failed": {
        "phase": phase, "detail": f"its runner on {host} ended without recording its end"}}


def _answer(hosts: Hosts, launched: dict, answer: Callable[[dict], None]) -> bool:
    """Answer one claimed launched run unless its runner still runs; whether it was answered.
    Recorded first, unless its caller recorded it before it died. A runner gone without
    recording its end (killed, or lost to a reboot) is recorded as failed, with whatever of its
    directory the host still keeps."""
    results = Path(launched["results"])
    if not (results / "rig.json").exists():
        remote = connect(hosts.host(launched["host"]))
        standing = run_state(remote, launched["run"])
        if standing == "running":
            return False  # a later command looks again
        if standing == "absent":
            # One an earlier collector fetched whole, with its end, and had removed before it died.
            results.mkdir(parents=True, exist_ok=True)
        else:
            sync.fetch_answer(remote, remote.path("runs", launched["run"]), results)
        ended = (json.loads((results / ENDED).read_text()) if (results / ENDED).exists()
                 else _vanished("runner", launched["host"]))
        outcome = Outcome(launched["run"], launched["host"], results, ended["codes"], ended["phases"],
                          skipped=ended.get("skipped") or {})
        record(None, launched["run"], launched["host"], outcome, ended["failed"])
    answer(launched)
    return True


def _fetch_rest(hosts: Hosts, launched: dict) -> None:
    """Fetch the rest of one answered run's directory, have the host prune it and remove its
    launched record. A run already resolved locally as `host_lost` has no reachable host to fetch
    from and drops its launched record immediately."""
    if state.host_lost_record(launched["results"]) is not None:
        state.Launched.remove(launched["run"])
        return
    remote = connect(hosts.host(launched["host"]))
    if run_state(remote, launched["run"]) != "absent":
        sync.fetch(remote, remote.path("runs", launched["run"]), Path(launched["results"]))
        HostRun(remote, launched["run"], launched["agent"]).fetched(wait=True)
    state.Launched.remove(launched["run"])
