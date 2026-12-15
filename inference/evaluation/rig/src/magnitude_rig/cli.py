"""mrig: the magnitude rig. Ask the hardware a question, through the instrument that answers it.

Every run that holds a host takes --purpose (what it settles) and --estimate (how long it
should take). It prints one line when it starts (where it runs, who holds that host, whether
this checkout's build is there) and the answer when it ends; build and job output go to log
files in its results directory. Run it as one background command: its end is the notification.
It ends with the run, or at your estimate, when it says what the run has done so far and leaves
it running for you to stop, or to wait on with a new estimate and the reason it needs one
(`mrig wait`).
"""

import argparse
import contextlib
import io
import json
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import ab, dashboard, engine, gate, ledger, offline, selectors, sources, state, step_profile, store, waterfall
from .connection import HostError, HostRun, HostUnavailable, connect, host_status, read, setup, setup_cache
from .host.cache import private_ip
from .hosts import Hosts
from .instruments import KINDS, REGISTRY, Instrument
from .instruments import cargo as instruments_cargo
from .results import CHILD, answer_fetched, follow, perform, record_answer


def _epilog() -> str:
    rows = []
    for kind, meaning in KINDS.items():
        rows.append(f"  {kind}: {meaning}")
        rows += [f"    {name:<9}{instrument.question}" for name, instrument in REGISTRY.items() if instrument.kind == kind]
        if gate.KIND == kind:
            rows.append(f"    {'gate':<9}{gate.QUESTION} (every topology at once)")
    rows.append(f"  {'ab':<11}Is B better or worse than A, by any instrument that measures? "
                "(mrig ab INSTRUMENT --base A --candidate B ...)")
    tools = [
        "  verify-offline  Run local offline verification via magnitude-inspect (no host needed)",
        "  replay CASE     Replay a saved case locally, or on --host via tiny shader bundle (no engine rebuild)",
        "  inspect    Who holds and waits on each host; a run's floor waterfall (inspect RUN); or a read-only command on one",
        "  dashboard  A live local web page of every host: holds, queue, utilization, memory, thermals",
        "  runs       This machine's runs in flight: phase, host, time against estimate",
        "  stale      The tests a source's changes reach: never passed, or changed since, per backend and hardware",
        "  logs RUN   Where a run's logs are, and the end of its current phase's",
        "  wait RUN   Follow a run past its estimate, with a new --estimate and its --justification",
        "  stop RUN   Stop a run (its host work is killed and its holds released)",
        "  fetch      Answer the ended runs whose caller is gone (every command does this first) and fetch them whole",
        "  setup HOST Install and verify build tools and enroll hosts in the shared cache",
    ]
    return "\n".join([
        "instruments (by the question each answers):", *rows, "",
        "host and run tools:", *tools, "",
        "A question no instrument answers: extend the instrument that owns its observable, or add",
        "one to instruments/ (mrig script runs anything meanwhile).",
    ])


def run_instrument(instrument: Instrument, arguments) -> int:
    if arguments.answering is not None:  # a collected run: from its fetched results, no source
        return answer_fetched(arguments, lambda results: instrument.answer(arguments, results), arguments.answering)
    with sources.opened(arguments.build) as source:
        return _run(instrument, arguments, source)


def _run(instrument: Instrument, arguments, source: sources.Source) -> int:
    def work(host: str) -> engine.Work:
        plan = instrument.plan(arguments, source, host)
        return engine.Work(
            sides=(engine.Side("source", source, plan.builds),),
            jobs=tuple(engine.Job("source", name, step) for name, step in plan.jobs),
            device=plan.device,
            acquires=plan.acquires,
            files=plan.files,
        )

    request = engine.Request(
        instrument=instrument.name,
        purpose=arguments.purpose,
        estimate=arguments.estimate,
        backend=arguments.backend,
        work=work,
        host=arguments.host,
    )
    return perform(arguments, request, lambda results: instrument.answer(arguments, results))


# Host and run tools ----------------------------------------------------------------------


def _inspect(arguments) -> int:
    raw = list(arguments.command)
    if raw[:1] == ["--"]:
        command = raw[1:]
        if not arguments.host:
            raise SystemExit("inspect -- COMMAND needs --host")
        hosts = Hosts.load()
        remote = connect(hosts.host(arguments.host))
        code, stdout, stderr = read(remote, remote.command(command, cwd=remote.root)[-1])
        print(stdout, end="")
        print(stderr, end="", file=sys.stderr)
        return code
    if not arguments.host and (raw or arguments.waterfall):
        parser = argparse.ArgumentParser(prog="mrig inspect")
        parser.add_argument("run")
        parser.add_argument("--waterfall", action="store_true")
        parser.add_argument("--top", type=step_profile.positive, default=arguments.top)
        options = parser.parse_args(raw)
        target = Path(options.run)
        run_dir = target if target.is_dir() else _results(options.run)
        output = waterfall.render_run(run_dir, top=options.top)
        if not output:
            raise SystemExit(f"inspect: no step or draft results found in {run_dir}")
        print(output)
        return 0
    hosts = Hosts.load()
    if raw:
        remote = connect(hosts.host(arguments.host))
        code, stdout, stderr = read(remote, remote.command(raw, cwd=remote.root)[-1])
        print(stdout, end="")
        print(stderr, end="", file=sys.stderr)
        return code
    names = hosts.resolve(arguments.host) if arguments.host else tuple(hosts.host(a) for a in hosts.known())

    def one(config):
        try:
            remote = connect(config)
            return remote, host_status(remote), None
        except HostError as error:
            return None, None, str(error)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for remote, status, error in pool.map(one, names):
            if error:
                print(error)
                continue
            ready = "ready" if remote.ready else "not set up"
            free = status["free_bytes"] / 1e9
            print(f"{remote.alias} ({'/'.join(remote.backends)}, {ready}, {free:.0f} GB free beyond its floor)")
            legacy = status["device_lock_held_elsewhere"]
            if legacy is not None:
                print(f"  device held outside mrig by {legacy.get('who', '?')} (run {legacy.get('run', '?')})")
            for entry in status["entries"]:
                print(
                    f"  {entry['state']:<7} {entry['kind']:<10} {entry['run']}  \"{entry.get('purpose', '')}\"  "
                    f"{engine.against_estimate(entry)}  ({entry['who']})"
                )
    return 0


def _runs(arguments) -> int:
    live = state.live_runs()
    orphans = [entry for entry in state.Launched.gone() if not (Path(entry["results"]) / engine.CODE).exists()]
    if not live and not orphans:
        print("no runs in flight on this machine")
    for run in live:
        queued, held = state.account(run, time.time())
        waiting = f", waiting behind {run['waiting_behind']}" if run.get("waiting_behind") else ""
        print(
            f"{run['run']}  {run['host']}  {run['phase']}{waiting}  queued {engine.duration(queued)}, "
            f"{engine.duration(held)} of {engine.duration(run['estimate'])}  \"{run['purpose']}\""
        )
    for orphan in orphans:
        print(f"{orphan['run']}  {orphan['host']}  orphaned (local caller gone; run `mrig stop --orphans` or `mrig stop {orphan['run']}`)")
    return 0


def _stale(arguments) -> int:
    """Each backend's stale tests at the source, by hardware class, in the configuration the
    cargo arguments build (`ledger.py`)."""
    from .instruments.test import stale_selection

    own = arguments.cargo[1:] if arguments.cargo[:1] == ["--"] else arguments.cargo
    with sources.opened(arguments.build) as source:
        found = ledger.Ledger()
        print(f"stale at {source.described()} as {instruments_cargo.configuration(own)}:")
        for backend in arguments.backend or selectors.BACKENDS:
            classes = found.classes(backend)
            print(f"{backend}:")
            for hardware, hosts in [*classes.items()] or [(None, [])]:
                stale = stale_selection(found, own, source, backend, hardware)
                where = f"{hardware} ({', '.join(hosts)})" if hardware else "no run recorded its hardware"
                print(f"  {where}: {ledger.summary(stale)}")
                never = [item for item in stale if item.why == "never run"]
                for item in stale:
                    if item.why != "never run" or arguments.all:
                        tests = "" if item.tests is None else ": " + ", ".join(item.tests[:None if arguments.all else 8])
                        print(f"    {item.binary.key}  {item.why}{tests}")
                if never and not arguments.all:
                    print(f"    {len(never)} executables never run (--all lists them)")
    return 0


def _results(run: str) -> Path:
    """The results directory of the run named (in full or by its end), in flight or not."""
    live = state.run_state(run)
    if live is not None:
        return Path(live["results"])
    matches = sorted(store.results().glob(f"*{run}"))
    if not matches:
        raise SystemExit(f"no run {run} in flight or in {store.results()}")
    return matches[-1]


def _logs(arguments) -> int:
    run = state.run_state(arguments.run)
    directory = str(_results(arguments.run) / "logs")
    if run is not None:
        current = os.path.join(directory, f"{run['phase']}.log")
    else:
        logs = sorted(os.listdir(directory)) if os.path.isdir(directory) else []
        current = os.path.join(directory, logs[-1]) if logs else None
    print(f"logs: {directory}")
    if current and os.path.exists(current):
        with open(current, errors="replace") as stream:
            tail = stream.read().splitlines()[-arguments.lines:]
        print(f"end of {os.path.basename(current)}:")
        for line in tail:
            print(f"  {line}")
    return 0


def _wait(arguments) -> int:
    results = _results(arguments.run)
    run = state.run_state(arguments.run)
    with open(results / engine.WAITS, "a") as stream:
        stream.write(json.dumps({"at": time.time(), "estimate_seconds": arguments.estimate,
                                 "justification": arguments.justification}) + "\n")
    return follow(results.name, results, run["pid"] if run else None, arguments.estimate)


def _stop_launched(launched: dict, hosts: Hosts) -> None:
    try:
        remote = connect(hosts.host(launched["host"]))
        stopped = HostRun(remote, launched["run"], launched["agent"]).stop()
    except HostUnavailable as error:
        failed = engine.mark_host_lost(launched["run"], launched["host"], Path(launched["results"]), str(error))
        print(f"{launched['run']}: {failed['detail']}; marked terminal locally ({engine.HOST_LOST})")
        return
    print(f"stopping {launched['run']} on {launched['host']}: {stopped}")


def _stop(arguments) -> int:
    """Stop the run through the process following it, which delivers the stop and fetches the
    run; with none, stop its runner directly (the next command fetches it). With `--orphans`,
    stop every launched run whose local caller is gone. A follower that has neither begun
    delivering its stop nor ended `STOP_SECONDS` after it is hung: it is ended, and its runner
    is stopped as a run whose caller is gone is. When the host cannot be reached, the run is
    resolved locally to terminal `host_lost` and removed from active runs."""
    if getattr(arguments, "orphans", False):
        if arguments.run is not None:
            raise SystemExit("stop: pass either RUN or --orphans, not both")
        orphans = [entry for entry in state.Launched.gone() if not (Path(entry["results"]) / engine.CODE).exists()]
        if not orphans:
            print("no orphaned runs on this machine")
            return 0
        hosts = Hosts.load()
        for launched in orphans:
            _stop_launched(launched, hosts)
        return 0
    if arguments.run is None:
        raise SystemExit("stop: specify RUN or --orphans")
    run = state.run_state(arguments.run)
    killed_caller = False
    if run is not None:
        already_stopping = "stopping" in run
        try:
            os.kill(run["pid"], signal.SIGTERM)
        except ProcessLookupError:
            state.RunState.remove(run["run"])
        else:
            print(f"stopping {run['run']} on {run['host']}")
            if _takes_stop(run, STOP_SECONDS, allow_stopping=not already_stopping):
                lost = state.host_lost_record(run.get("results"))
                if lost is not None:
                    print(f"{run['run']}: {lost['detail']}; marked terminal locally ({state.HOST_LOST})")
                return 0
            try:
                os.kill(run["pid"], signal.SIGKILL)
            except ProcessLookupError:
                pass
            if not _takes_stop(run, STOP_SECONDS, allow_stopping=False):
                raise SystemExit(f"{run['run']}: its caller {run['pid']} did not end when killed")
            state.RunState.remove(run["run"])
            killed_caller = True
            print(f"{run['run']}: its caller did not take the stop in {STOP_SECONDS:.0f} s; ended it")
    launched = next((value for value in state.Launched.gone() if value["run"].endswith(arguments.run)), None)
    if launched is None:
        if killed_caller:
            return 0
        raise SystemExit(f"no run {arguments.run} in flight on this machine")
    _stop_launched(launched, Hosts.load())
    return 0


# How long a run's caller has to begin delivering its stop (`engine._stop_when`).
STOP_SECONDS = 30.0


def _takes_stop(run: dict, seconds: float, *, allow_stopping: bool = True) -> bool:
    """Whether run `run`'s caller, within `seconds`, has ended or (when `allow_stopping`)
    begun delivering its stop."""
    deadline = time.monotonic() + seconds
    while True:
        current = state.run_state(run["run"])
        if current is None or current["pid"] != run["pid"] or (allow_stopping and "stopping" in current):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.2)


def _collect(out, *, rest: bool) -> int:
    """Answer the ended runs whose caller is gone; how many. A run is answered by its own
    command again, answering from its fetched results alone (`results.answer_fetched`: no source
    is opened), or by its record where this checkout cannot read the command. With `rest`, fetch
    the rest of every answered run here; without, in a `mrig fetch` of its own, which this
    command does not wait for."""
    def answer(launched: dict) -> None:
        printed = io.StringIO()
        try:
            with contextlib.redirect_stderr(io.StringIO()) as refused:
                arguments = parser().parse_args(launched["command"])
        except SystemExit:
            # Launched records are this machine's, any checkout's: one whose command this
            # checkout's mrig cannot read is answered by its record, never left owed forever.
            record = json.loads((Path(launched["results"]) / "rig.json").read_text())
            printed.write(f"mrig: this checkout's mrig cannot read {launched['run']}'s command "
                          f"({refused.getvalue().strip().splitlines()[-1]}); its record: failed "
                          f"{record['failed']}, job codes {record['codes']}; results in {launched['results']}\n")
            code = 1
        else:
            arguments.argv, arguments.answering = launched["command"], launched["run"]
            try:
                with contextlib.redirect_stdout(printed):
                    code = arguments.handler(arguments)
            except Exception as error:
                printed.write(
                    f"mrig: answering {launched['run']} failed ({type(error).__name__}: {error}); "
                    f"results in {launched['results']}\n"
                )
                code = 1
        record_answer(Path(launched["results"]), printed.getvalue(), code)
        print(f"mrig: {launched['run']} ended without its caller; fetched, and its answer:", file=out)
        print(printed.getvalue().rstrip(), file=out, flush=True)

    answered, unfetched = engine.collect(Hosts.load(), answer, rest=rest)
    if unfetched:
        _fetch_detached()
    return len(answered)


def _fetch_detached() -> None:
    """`mrig fetch` in a session of its own, its output in the rig's `fetch.log`."""
    state.HOME.mkdir(parents=True, exist_ok=True)
    with open(state.HOME / "fetch.log", "a") as log:
        subprocess.Popen([sys.executable, "-m", "magnitude_rig.cli", "fetch"], stdin=subprocess.DEVNULL,
                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def _fetch(arguments) -> int:
    if not _collect(sys.stdout, rest=True):
        print("nothing to answer")
    return 0


def _setup(arguments) -> int:
    from .host.controller import controller
    from .host.setup import route_ip

    hosts = Hosts.load()
    configs = dict.fromkeys(c for name in arguments.names for c in hosts.resolve(name))
    replace = bool(arguments.cache_client)
    if replace and len(configs) != 1:
        raise SystemExit("setup --cache-client requires one cache host")

    failed = set()
    clients = set()
    with ThreadPoolExecutor() as pool:
        pending = {config: pool.submit(setup, config) for config in configs}
        for config, future in pending.items():
            try:
                report, client = future.result()
                print(f"{config.alias}:\n{report.rstrip()}")
                if client:
                    clients.add(client)
            except HostError as error:
                print(f"mrig: {error}", file=sys.stderr)
                failed.add(config.alias)

    server = next(iter(configs)) if replace else hosts.host("sparky")
    if server.alias in failed or len(failed) == len(configs):
        return 1
    if replace or server.alias in hosts.known() or server in configs:
        try:
            if replace:
                clients = set(arguments.cache_client)
            elif address := route_ip():
                clients.add(address)
            print(f"{server.alias} cache: {setup_cache(server, clients, replace=replace).strip()}")
            if not replace and address and (message := controller()):
                print(message)
        except (HostError, RuntimeError, ValueError, OSError, subprocess.SubprocessError) as error:
            print(f"mrig: {error}", file=sys.stderr)
            return 1
    return int(bool(failed))


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(
        prog="mrig", description=__doc__, epilog=_epilog(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = top.add_subparsers(dest="action", required=True, metavar="COMMAND")
    for name, instrument in REGISTRY.items():
        command = commands.add_parser(
            name, help=instrument.question,
            description=f"{instrument.question} (observes: {instrument.observable})",
        )
        selectors.add(command, instrument.selectors)
        instrument.configure(command)
        command.set_defaults(handler=lambda arguments, i=instrument: run_instrument(i, arguments))
    ab.configure(commands.add_parser("ab", help="compare two builds by any measuring instrument"))
    gate.configure(commands.add_parser("gate", help=gate.QUESTION))
    offline.configure_verify_offline(
        commands.add_parser("verify-offline", help="run local offline verification via magnitude-inspect")
    )
    offline.configure_replay(
        commands.add_parser("replay", help="replay a saved case locally or on a remote host via shader bundle")
    )

    command = commands.add_parser("inspect", help="host holds and queues, a run's floor waterfall, or a read-only command")
    command.add_argument("--host")
    command.add_argument("--waterfall", action="store_true", help="inspect a run's timings and floor evidence")
    command.add_argument("--top", type=step_profile.positive, default=step_profile.TOP,
                         help="show the slowest N operations and kernels per phase in a saved run")
    command.add_argument("command", nargs=argparse.REMAINDER)
    command.set_defaults(handler=_inspect)
    dashboard.configure(commands.add_parser("dashboard", help="live web page of hosts and their queues"))
    commands.add_parser("runs", help="this machine's runs in flight").set_defaults(handler=_runs)
    command = commands.add_parser("stale", help="the tests a source's changes reach, by backend and hardware",
                                  description=ledger.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    selectors.add(command, ("build",))
    command.add_argument("--backend", choices=selectors.BACKENDS, action="append", help="(repeatable; default all)")
    command.add_argument("--all", action="store_true", help="list every stale executable and test")
    command.add_argument("cargo", nargs=argparse.REMAINDER,
                         help="cargo test's arguments after --, as `mrig test --stale` takes them: the packages "
                              "(-p) and the configuration (--release, features) to judge, e.g. -- -p seismic --release")
    command.set_defaults(handler=_stale)
    command = commands.add_parser("logs", help="a run's logs")
    command.add_argument("run")
    command.add_argument("--lines", type=int, default=30)
    command.set_defaults(handler=_logs)
    command = commands.add_parser("wait", help="follow a run past its estimate, only when the duration is necessary")
    command.add_argument("run")
    command.add_argument("--estimate", type=selectors.seconds, required=True,
                         help="how much longer it should take, e.g. 20m")
    command.add_argument("--justification", required=True,
                         help="why the run needs this long, and why the first estimate was wrong")
    command.set_defaults(handler=_wait)
    command = commands.add_parser("stop", help="stop a run, or all orphaned runs (--orphans)")
    command.add_argument("run", nargs="?")
    command.add_argument("--orphans", action="store_true",
                         help="stop every launched run whose local caller is gone")
    command.set_defaults(handler=_stop)
    commands.add_parser("fetch", help="answer the ended runs whose caller is gone and fetch them whole").set_defaults(handler=_fetch)
    command = commands.add_parser("setup", help="prepare and verify hosts")
    command.add_argument("names", nargs="+", help="hosts or pools")
    command.add_argument("--cache-client", type=private_ip, action="append", default=[], metavar="IP",
                         help="replace the cache allowlist with these Tailscale IPs (admin, repeatable)")
    command.set_defaults(handler=_setup)
    return top


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    arguments = parser().parse_args(argv)
    arguments.argv = argv  # a run's own process is this command again (`results.perform`)
    arguments.answering = None  # set only to answer a collected run (`_collect`)
    local_offline = getattr(arguments, "offline_local", False) or (
        arguments.handler is offline.run_replay and not arguments.host
    )
    if arguments.handler is _inspect and not arguments.host and arguments.command:
        local_offline = True
    if CHILD not in os.environ and arguments.handler is not _fetch and not local_offline:
        _collect(sys.stderr, rest=False)  # runs whose caller is gone, now ended
    try:
        return arguments.handler(arguments)
    except sources.SourceUnavailable as error:  # outside a git worktree, or a ref it cannot build
        raise SystemExit(f"mrig: {error}") from None


if __name__ == "__main__":
    sys.exit(main())
