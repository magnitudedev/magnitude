"""`step`: how fast is the model's step on this template, prefill and decode, and where does the
decode step's time go?

The harness `time` on one template (its context) and `--sequences` decoded together (one by
default; sequence k is the template's lane k, so C sequences are C distinct requests), without
drafting (the drafter is `draft`'s), on the host's kernel cache (so stored tuning is
reused, never searched afresh between runs), or, under `--cold`, caches of the run's own: the median
step with its 95% interval from the measured steps, the launches per step, and the device
time per entry from `--attribution` further steps, each launch timed alone; and the prefill of
the context, the median of `--prefill-samples` warm samples (after a cold one) with its
interval, each, like the decode window, run with a streamed load's expert bank at rest (the
harness sets the others apart), and (with attribution) one further prefill's device time per entry.

`--weight-cap BYTES` (repeatable) also times the model streamed under each cap, in the same
hold after the resident load: each streamed load reads its routed experts from storage (`fresh`
jobs), and its decode is judged against the performance model predicted from the resident
load's decode and the load's own read line and conversion, and against what assessment
estimates from the executor costs the measurement job (`magnitude-assess` on the model) stores
and the generic miss model. Each
streamed cell reports its speed against resident, the model's prediction and their ratio, the
estimate and its ratio, its misses and how they were anticipated, and whether its reads were
served from the file cache (its timing is then void). Each also reports its performance bar, the
best step any implementation could reach at the cap on this machine (the oracle bank's misses
served at host memory's measured rate beside the layers' hits), with the gaps measured − model
(implementation) and model − bar (design, by term). What a streamed load holds against its
charge is `memory`'s.

`--resident RUN` takes the resident cell from earlier step run RUN's recorded result instead of
timing it again, when the question is only the streamed cells': the streamed cells are predicted
from, and the ratios and verdict read, that record. Only a record of the same resident cell
serves (`_accept_resident`): the same host, model, backend, build identity, template file, sequences,
lookahead, timing and tuning budget; any other refuses the host, so the run goes to the host the
record was measured on, or fails naming what differs.

`--streamed-only` asks only the streamed cells' absolute terms (their steps, the window's device
busy and idle, its boundaries' held and queued time, the bank's reads, the estimate), so it times
no resident cell: no streamed cell is priced against one (no model, no bar, no tokens compared),
and its answer holds no × resident ratio, by construction and as an invariant it checks.

Every cell reports actual preparation and load work per device. A deferred rank
invalidates the comparison. `--tuning-budget` limits optional preparation time.
`--tuning-record FILE` writes the selected executable identities. `--tuning-replay FILE`
requires exactly that set on a later run. `--tuning-defaults` runs normal compiler choices.
Use `--tuning own` under `mrig ab step` to compare builds that change executable selection.
"""

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path

from .. import step_profile, store, sync, templates
from ..engine import Refused, Step, Weights
from . import Answer, Instrument, JobResult, Measure, Plan, harness, lacking, unrecorded
from .assess import preceded, priced
from .resolution import median_interval

SHOWN = 12
UNMEASURED = "magnitude-assess: not measured: "


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--feasible-experiment", action="store_true",
                        help="time one plain resident shape with isolated feasible programs and synchronized "
                             "steps. Reports experimental prefill and decode tok/s with dispatch receipts. "
                             "No optimized performance claim, serving authorization, qualification or A/B reuse")
    parser.add_argument("--sequences", type=int, default=1,
                        help="sequences prefilled and decoded together, lanes 0 … n − 1 of the template, "
                             "each at its context (default 1)")
    parser.add_argument("--warm", type=int, default=8,
                        help="decode steps before the measured ones (default 8)")
    parser.add_argument("--steps", type=int, default=64, help="measured decode steps (default 64)")
    parser.add_argument("--prefill-samples", type=int, default=6,
                        help="warm prefill samples of the context, after one cold (default 6)")
    parser.add_argument("--attribution", type=int, default=3,
                        help="further decode steps attributed by operation and kernel (default 3, minimum 1)")
    parser.add_argument("--top", type=step_profile.positive, default=step_profile.TOP,
                        help="show the slowest N operations and kernels in each phase (default 12)")
    parser.add_argument("--lookahead", choices=("on", "off"),
                        help="queue a successor before completion (default on, off for --feasible-experiment)")
    parser.add_argument("--weight-cap", type=int, action="append", metavar="BYTES",
                        help="also time the model streamed under this weight cap, its experts read from storage (repeatable)")
    parser.add_argument("--tuning", choices=("replay-base", "own"), default="replay-base",
                        help="under ab: every round runs the base's first tuning (default), or each side its own")
    parser.add_argument("--untimed", action="store_true",
                        help="the question counts, not times (a routing trace): hold the device without the "
                             "thermal gate, which only timed measurements need, and measure no overlap; its "
                             "times are not judged")
    parser.add_argument("--resident", metavar="RUN",
                        help="take the resident cell from step run RUN's recorded result, not timed again "
                             "(with --weight-cap; refused unless RUN measured the same host, model, backend, "
                             "build, template file, sequences, lookahead, timing and tuning budget)")
    parser.add_argument("--streamed-only", action="store_true",
                        help="with --weight-cap: time no resident cell; report the streamed cells' absolute "
                             "terms alone, never a ratio to resident")
    parser.add_argument("--fresh-tuning", action="store_true",
                        help="the resident load searches afresh, ignoring stored tuning results: "
                             "its trace is then the whole search, for a curve of tuning over time")
    parser.add_argument("--cold", action="store_true",
                        help="time two loads in a row on caches of the run's own, empty when it starts: its "
                             "kernel cache, its user cache (the program store and probe answers) and CUDA's "
                             "driver JIT cache; the first load is cold, the second warm, and each one's wall "
                             "time is reported. The OS Metal shader cache is the user's, which this does not reach")
    parser.add_argument("--tuning-budget", type=float, metavar="SECONDS",
                        help="seconds available for optional program preparation")
    pin = parser.add_mutually_exclusive_group()
    pin.add_argument("--tuning-defaults", action="store_true",
                     help="use normal compiler choices without an artifact reference")
    pin.add_argument("--tuning-record", type=Path, metavar="FILE",
                     help="record compiler-selected artifact identities in FILE")
    pin.add_argument("--tuning-replay", type=Path, metavar="FILE",
                     help="require this run to form exactly the artifacts recorded in FILE")


def _experimental(arguments) -> bool:
    """Recorded invocations from before this flag are standard timings."""
    return getattr(arguments, "feasible_experiment", False)


def kernels(arguments) -> str:
    """The kernel cache the run's loads use: its own under `--cold`, else the one every checkout shares."""
    return f"{{runs}}/{sync.RUN_KERNELS}" if arguments.cold else "{engine_cache}/kernels"


def caches(arguments) -> tuple[tuple[str, str], ...]:
    """The environment of the run's loads: under `--cold`, the user cache the program store and
    probe answers are kept in, and CUDA's driver JIT cache, are the run's own too, so its first
    load forms everything and its second nothing it formed."""
    if not arguments.cold and not _experimental(arguments):
        return ()
    own = f"{{runs}}/{sync.RUN_CACHES}"
    return (("XDG_CACHE_HOME", f"{own}/user"), ("CUDA_CACHE_PATH", f"{own}/nv"))


def template(arguments) -> Path:
    """The run's template file: lanes 0 … `--sequences` − 1 of `--template`."""
    return templates.file(arguments.template, arguments.sequences)


def time(arguments, *extra: str) -> tuple[str, ...]:
    return (
        harness.EXECUTABLE, "time",
        "--artifacts", "{artifacts}", "--template", templates.argument(template(arguments)),
        "--output", "{run_dir}", "--build-identity", "{build_file}",
        *(("--feasible-experiment",) if _experimental(arguments) else ("--cache-dir", kernels(arguments))),
        "--device", arguments.backend,
        "--concurrency", str(arguments.sequences),
        "--warm", str(arguments.warm), "--steps", str(arguments.steps),
        "--attribution-steps", str(arguments.attribution),
        *(("--prefill-attribution",) if arguments.attribution else ()),
        "--prefill-samples", str(arguments.prefill_samples + 1),
        "--lookahead", arguments.lookahead or ("off" if _experimental(arguments) else "on"),
        *(("--untimed",) if arguments.untimed else ()),
        *(("--tuning-budget", str(arguments.tuning_budget)) if arguments.tuning_budget else ()),
        *_pin(arguments), *extra,
    )  # fmt: skip


def _pin(arguments) -> tuple[str, ...]:
    """The harness's arguments for the tuning pin `arguments` names."""
    if arguments.tuning_defaults:
        return ("--tuning-defaults",)
    if arguments.tuning_record:
        return harness.RECORD
    if arguments.tuning_replay:
        return ("--tuning-replay", f"{{inputs}}/{arguments.tuning_replay.name}")
    return ()


def jobs(arguments, prefix: str, *pinning: str) -> tuple[tuple[str, Step], ...]:
    """The resident step (unless taken from a record, `--resident`), then, under weight caps, the
    measurement and each streamed step, predicted from the resident step's result
    (`{runs}/<prefix>step`, or the record's in the inputs)."""
    if arguments.streamed_only:
        resident, against = (), ()
    elif arguments.resident is None:
        fresh = ("--fresh-tuning",) if arguments.fresh_tuning else ()
        load = Step("time", time(arguments, *pinning, *fresh), env=caches(arguments))
        resident = (("step", load), *((("warm", load),) if arguments.cold else ()))
        against = ("--resident-decode", f"{{runs}}/{prefix}step/result.json")
    else:
        resident, against = (), ("--resident-decode", f"{{inputs}}/{_recorded(arguments).name}")
    if not arguments.weight_cap:
        return resident
    caps = tuple(
        (harness.streamed(cap), Step("time", time(
            arguments, *pinning, "--weight-cap", str(cap), *against,
        ), env=caches(arguments), fresh=True))
        for cap in arguments.weight_cap
    )  # fmt: skip
    return (*resident, *caps)


def plan(arguments, source, host) -> Plan:
    if arguments.attribution < 1:
        raise SystemExit("step: --attribution must be positive for prefill and decode profiling")
    if _experimental(arguments) and (
        arguments.weight_cap or arguments.resident is not None or arguments.streamed_only or arguments.cold
        or arguments.untimed or arguments.fresh_tuning or arguments.tuning_budget is not None
        or arguments.tuning_defaults or arguments.tuning_record or arguments.tuning_replay
        or arguments.lookahead == "on"
    ):
        raise SystemExit("step: --feasible-experiment requires a plain resident timed run without tuning, "
                         "lookahead, cache comparisons, recorded loads or weight caps")
    if arguments.streamed_only and not arguments.weight_cap:
        raise SystemExit("step: --streamed-only times streamed cells; give --weight-cap")
    if arguments.streamed_only and arguments.resident is not None:
        raise SystemExit("step: --streamed-only takes no resident cell, recorded or timed; drop --resident")
    if arguments.resident is not None:
        if not arguments.weight_cap:
            raise SystemExit("step: --resident serves streamed cells; give --weight-cap")
        _accept_resident(arguments, _wanted(arguments, source, host))
    if arguments.cold and (arguments.weight_cap or arguments.resident is not None or arguments.streamed_only):
        raise SystemExit("step: --cold times a resident load cold and then warm; it takes no streamed cell")
    if arguments.tuning_record and arguments.tuning_record.exists():
        raise SystemExit(f"step: {arguments.tuning_record} is recorded already; a reference is recorded once")
    if arguments.tuning_replay and not arguments.tuning_replay.is_file():
        raise SystemExit(f"step: {arguments.tuning_replay} is not a recorded tuning")
    return priced(Plan(
        builds=(harness.BUILD,),
        jobs=jobs(arguments, ""),
        device="device" if arguments.untimed else "timed",
        acquires=Weights(arguments.model),
        files=(template(arguments), *(() if arguments.resident is None else (_recorded(arguments),)),
               *((arguments.tuning_replay,) if arguments.tuning_replay else ())),
    ), bool(arguments.weight_cap), arguments.backend)


def _recorded(arguments) -> Path:
    """Where run `--resident`'s resident result is recorded."""
    return store.results() / arguments.resident / "step" / "result.json"


def _option(command: list, flag: str) -> str | None:
    return command[command.index(flag) + 1] if flag in command else None


def _identity(record: dict) -> dict:
    """What a harness `time` record's cells were measured as: where, of what and how."""
    if record.get("tool") == "harness.time.step_experiment" or "experiment" in record.get("measurements", {}):
        raise Refused("a feasible experiment cannot supply a resident benchmark")
    command = record["command"]
    replay = _option(command, "--tuning-replay")
    return {
        "host": record["host"]["alias"], "model": record["model"], "build": record["build"],
        "backend": _option(command, "--device"),
        "sequences": _option(command, "--concurrency"), "lookahead": _option(command, "--lookahead"),
        "untimed": "--untimed" in command, "tuning_budget": _option(command, "--tuning-budget"),
        "tuning_defaults": "--tuning-defaults" in command,
        "tuning_replay": replay and Path(replay).name,
        "templates": [entry["digest"] for entry in record["templates"]],
    }


def _wanted(arguments, source, host: str) -> dict:
    """`_identity` of the cells this run would measure on `host`."""
    return {
        "host": host, "model": arguments.model, "build": source.identity.to_json(),
        "backend": arguments.backend, "sequences": str(arguments.sequences),
        "lookahead": arguments.lookahead or "on", "untimed": arguments.untimed,
        "tuning_budget": str(arguments.tuning_budget) if arguments.tuning_budget else None,  # as `time` passes it
        "tuning_defaults": arguments.tuning_defaults,
        "tuning_replay": arguments.tuning_replay and arguments.tuning_replay.name,
        "templates": [hashlib.sha256(template(arguments).read_bytes()).hexdigest()],
    }


def _accept_resident(arguments, wanted: dict) -> None:
    """Whether run `--resident`'s recorded resident cell can serve this run: raises Refused
    unless the step succeeded and was measured as `wanted` (`_identity`), naming each
    difference. The one judge of a recorded resident step."""
    path = _recorded(arguments)
    if not path.is_file() or not (path.parent.parent / "rig.json").is_file():
        raise Refused(f"run {arguments.resident} has no recorded resident step ({path})")
    result = _recorded_step(arguments)
    if result.code != 0:
        raise Refused(f"run {arguments.resident}'s resident step exited {result.code}")
    recorded = _identity(json.loads(path.read_text()))
    differs = [f"{name} {recorded[name]!r}, not {wanted[name]!r}" for name in wanted if recorded[name] != wanted[name]]
    if differs:
        raise Refused(f"run {arguments.resident}'s resident step was measured at another " + "; ".join(differs))


def _recorded_step(arguments) -> JobResult:
    directory = _recorded(arguments).parent
    code = json.loads((directory.parent / "rig.json").read_text())["codes"].get("step")
    return JobResult(directory, directory.parent / "logs" / "job-step.log", code)


def alternate(arguments, side: str, index: int) -> tuple[tuple[str, Step], ...]:
    if _experimental(arguments):
        raise SystemExit("ab step: --feasible-experiment timings are isolated from performance comparisons")
    if arguments.resident is not None:
        raise SystemExit("ab step: each side's resident step is timed in its own rounds; --resident is step's alone")
    if arguments.tuning_record:
        raise SystemExit("ab step: a reference is recorded by step; under ab give --tuning-replay")
    if arguments.tuning == "own" or _pin(arguments):
        pinning = ()
    elif side == "base" and index == 0:
        pinning = harness.RECORD
    else:
        pinning = harness.REPLAY
    return preceded(jobs(arguments, f"{side}-r{index}-", *pinning), bool(arguments.weight_cap), arguments.backend)


def _digests(result: JobResult, detail: dict) -> str:
    """What makes the decode comparable with another run's: its template, the digest of each
    lane's rendered prompt and of the tokens it selected; two runs compare only when all match."""
    decode = cell(result, "decode")
    if missing := lacking(decode, "template", "prompt_sha256") + lacking(detail, "selected_sha256"):
        return unrecorded("digests", missing)
    prompts = ",".join(digest[:12] for digest in decode["prompt_sha256"])
    return f"  {decode['template']} · prompt {prompts} · selected {detail['selected_sha256'][:12]}"


def cell(result: JobResult, phase: str) -> dict:
    record = json.loads((result.directory / "result.json").read_text())
    return next(cell for cell in record["measurements"]["speed"] if cell["phase"] == phase)


# What a step answer measures, which every build's record must hold (`lacking`).
DECODE_MEASURED = ("detail.steps",)
PREFILL_MEASURED = ("detail.samples_ms", "detail.rows")
STREAMED_MEASURED = ("detail.window.wall_ms_per_step",)
# The optional sections' fields, each rendered only when a build records all of them.
ENTRY_FIELDS = ("entry", "device_ms_per_step", "launches_per_step", "share")
MODEL_FIELDS = (
    "miss_shares.reading", "miss_shares.unanticipated", "figures.overhead_ms",
    "predicted_tok_s", "ratio", "misses_per_step", "all_hit_steps", "window_steps",
)
PAGE_FIELDS = ("expert_pages",)
GROUP_FIELDS = ("layers", "groups", "sizes", "steps", "measured_ms", "bar_ms", "ratio", "bar_terms", "ceilings",
                "achieved")
LAYER_FIELDS = ("union", "conveyed", "pulled", "seeded", "parked_ms")
CEILING_FIELDS = ("convert_us_per_record", "link_bytes_per_second")
TERM_FIELDS = ("read_ms", "resident_ms", "convert_ms", "link_ms")
ACHIEVED_FIELDS = ("convert_ms", "copy_ms", "copy_us_per_record")


def _unmeasured(result: JobResult, *decode: str) -> str | None:
    """Why the job's record holds no measurement this answer can read, if it does not."""
    record = json.loads((result.directory / "result.json").read_text())
    phases = {cell["phase"]: cell for cell in record["measurements"]["speed"]}
    missing = [f"{phase} cell" for phase in ("decode", "prefill") if phase not in phases]
    if not missing:
        missing = (lacking(phases["decode"], *DECODE_MEASURED, *decode)
                   + lacking(phases["prefill"], *PREFILL_MEASURED))
    if not missing and any(lacking(step, "interval_ms") for step in phases["decode"]["detail"]["steps"][1:]):
        missing = ["decode step interval_ms"]  # each step's time from the completion before it
    return f"this build's harness records no {', '.join(missing)}" if missing else None


def _entries(detail: dict) -> list[dict] | str:
    """The attribution's entries, slowest first, or why this build's record has none to show."""
    attribution = detail.get("attribution") or {}
    entries = attribution.get("entries", [])
    missing = sorted({path for row in entries for path in lacking(row, *ENTRY_FIELDS)})
    if missing:
        return unrecorded("attribution", missing)
    return sorted((row for row in entries if row["device_ms_per_step"] is not None),
                  key=lambda row: -row["device_ms_per_step"])


def _table(title: str, entries: list[dict] | str, unit: str) -> list[str]:
    if isinstance(entries, str):
        return [entries]
    lines = [f"  {title:<44}{unit:>9}{'launches':>10}{'share':>8}"]
    for row in entries[:SHOWN]:
        lines.append(
            f"  {row['entry'][:43]:<44}{row['device_ms_per_step']:>9.3f}"
            f"{row['launches_per_step']:>10.1f}{100 * row['share']:>7.1f}%"
        )
    if len(entries) > SHOWN:
        rest = sum(row["device_ms_per_step"] for row in entries[SHOWN:])
        lines.append(f"  {f'{len(entries) - SHOWN} more entries':<44}{rest:>9.3f}")
    return lines


def _timed(arguments, result: JobResult) -> tuple[dict, dict, float, float, float, float]:
    detail = cell(result, "decode")["detail"]
    prefill = cell(result, "prefill")["detail"]
    return _intervals(detail, prefill)


def _intervals(detail: dict, prefill: dict) -> tuple[dict, dict, float, float, float, float]:
    # Each step's time from the completion before it (the first has none; `_unmeasured` refuses
    # a record whose later steps lack one).
    step_ms, half = median_interval([step["interval_ms"] for step in detail["steps"][1:]])
    prefill_ms, prefill_half = median_interval(list(prefill["samples_ms"]))
    return detail, prefill, step_ms, half, prefill_ms, prefill_half


def _unavailable(value) -> str | None:
    """Why a recorded figure is unavailable, where the harness recorded one."""
    return value.get("unavailable") if isinstance(value, dict) else None


def _group(group: dict | None) -> list[str]:
    """The prefill's last timed sample, run whole as prompt groups, against the harness's bar
    (`bar::PrefillBar`): the slowest of the groups' cold bytes read at the storage device's peak,
    the resident prefill plus the conveyed records' convert at the convert's ceiling, and the bytes
    moved over a host tier's link at the link's ceiling; or why the harness could not price it.
    Beside it, the ceilings, and what the run's own convert and tier copy achieved (the attributed
    prefill). Then what the layers took: the union per layer and group, the experts conveyed (read
    from the file), pulled (from the host tier) and seeded, and what the steps waited for experts."""
    if group is None:
        return ["  prompt groups: none (the prompt did not run whole in groups)"]
    missing = lacking(group, *GROUP_FIELDS) or sorted(
        {path for layer in group["layers"] for path in lacking(layer, *LAYER_FIELDS)}
        | {f"ceilings.{path}" for path in lacking(group["ceilings"], *CEILING_FIELDS)}
        | (set() if group["bar_terms"] is None else
           {f"bar_terms.{path}" for path in lacking(group["bar_terms"], *TERM_FIELDS)})
        | (set() if _unavailable(group["achieved"]) else
           {f"achieved.{path}" for path in lacking(group["achieved"], *ACHIEVED_FIELDS)})
    )
    if missing:
        return [unrecorded("prompt groups", missing)]
    layers = group["layers"]
    unions = [layer["union"] / group["groups"] for layer in layers]
    pulled = sum(layer["pulled"] for layer in layers)
    sizes = sorted(set(group["sizes"]))
    lines = [f"  {group['groups']} prompt groups of {'/'.join(map(str, sizes))} steps, {group['steps']} in all · "
             f"measured {group['measured_ms']:.1f} ms · "
             + (f"no bar ({reason})" if (reason := _unavailable(group["bar_ms"])) else
                f"bar {group['bar_ms']:.1f} ms · bar/measured {group['ratio']:.3f}")]
    terms = group["bar_terms"]
    if terms is not None:
        lines.append(f"  bar terms: read {terms['read_ms']:.1f} ms · device "
                     f"{terms['resident_ms'] + terms['convert_ms']:.1f} ms (resident {terms['resident_ms']:.1f} + "
                     f"convert {terms['convert_ms']:.1f}) · link {terms['link_ms']:.1f} ms")
    ceilings, achieved = group["ceilings"], group["achieved"]
    convert = ceilings["convert_us_per_record"]
    link = ceilings["link_bytes_per_second"]
    lines.append("  ceilings: convert " + (f"unavailable ({reason})" if (reason := _unavailable(convert)) else
                                           f"{min(convert):.1f}–{max(convert):.1f} µs/record")
                 + " · link " + ("none (unified memory)" if link is None else
                                 f"unavailable ({reason})" if (reason := _unavailable(link)) else
                                 f"{link / 1e9:.2f} GB/s"))
    if reason := _unavailable(achieved):
        lines.append(f"  achieved: unavailable ({reason})")
    else:
        copy = achieved["copy_us_per_record"]
        lines.append(f"  achieved: convert {achieved['convert_ms']:.1f} ms · copy {achieved['copy_ms']:.1f} ms"
                     + ("" if copy is None else f" ({copy:.1f} µs/record)"))
    lines.append(
        f"  union per layer and group {min(unions):.0f}–{max(unions):.0f} (mean {sum(unions) / len(unions):.1f}) · "
        f"conveyed {sum(layer['conveyed'] for layer in layers)} · pulled {pulled} · "
        f"seeded {sum(layer['seeded'] for layer in layers)} · "
        f"waited for experts {sum(layer['parked_ms'] for layer in layers):.1f} ms")
    return lines


def _lines(figures: dict) -> list[str]:
    """The lines a streamed layer's misses are served by, as the load measured them, each distinct
    one once (layers of one record form share them): a tier record read in place (`served`, and
    `shared` beside a prompt group's transfers), a layer's file misses' landings past their read
    (the line through landings of one record and of a request's at once), and the CPU site (a
    record's seconds on the device and through their one memory, and the split it chose of the
    layer's features with the CPU's request line measured there)."""
    if "tier" not in figures:
        return ["  lines not recorded by this build's harness"]
    us = 1e6
    line = lambda record: f"{record['fixed_seconds'] * us:.1f} µs + {record['record_seconds'] * us:.1f} µs/record"
    lines = []
    tiers = {(line(tier["served"]), None if tier.get("shared") is None else line(tier["shared"]))
             for tier in figures["tier"] if tier is not None}
    for served, shared in sorted(tiers, key=str):
        lines.append(f"  tier read in place {served}" + ("" if shared is None else f" · beside a prompt group {shared}"))
    if not tiers:
        lines.append("  tier none: the bank has no host tier")
    files = sorted({line(file["landing"]) for file in figures.get("file") or [] if file})
    lines += [f"  file landings past their read {landing}" for landing in files]
    def share(site: dict) -> str:
        if site["share"] == "None":
            return f"split {site['features']} of {site['features']} features"
        features = site["share"]["Features"]
        return f"split {features['extent']} of {site['features']} features, its CPU request {line(features['request'])}"
    sites = sorted({(site["device_record_seconds"], site["memory_record_seconds"], share(site))
                    for site in figures.get("site") or [] if site})
    lines += [f"  CPU site: device {device * us:.1f} µs/record, memory {memory * us:.1f} µs/record · {chosen}"
              for device, memory, chosen in sites]
    return lines


EVENT = "magnitude-harness: event "
LANDINGS = "expert landings"
COMPLETE = "the host tier keeps every expert"


def _hints(detail: dict) -> list[str]:
    """The window's hints by the engine's one recall and precision (`HintCost::recall`,
    `HintCost::precision`): recall over the misses a ring could save, its early landings among
    them; the unhintable misses (layers no ring hints) on a line of their own."""
    hints = (detail.get("reads") or {}).get("hints")
    if not hints or "recall" not in hints:
        return []
    steps = hints["layer_steps"] / len(detail["experts"]) if detail.get("experts") and hints["layer_steps"] else None
    per = (lambda count: f"{count / steps:.1f}/step") if steps else (lambda count: str(count))
    recall = "unmeasured" if hints["recall"] is None else f"{hints['recall']:.3f}"
    precision = "unmeasured" if hints["precision"] is None else f"{hints['precision']:.3f}"
    return [
        f"  hints recall {recall} (named {per(hints['named'])}, {per(hints['early'])} landed early, of "
        f"{per(hints['hintable'] + hints['early'])} hintable) · precision {precision} of "
        f"{per(hints['candidates'])} candidates · reads {per(hints['reads'])}",
        f"  unhintable misses {per(hints['unhintable'])} (layers no ring hints)",
    ]


def _bank(result: JobResult) -> list[str]:
    """What the load's expert bank did, from its log: when its host tier first kept every expert,
    each growth decision's outcome counted (the same decision is made once while its inputs hold),
    each resize that finished (its holding, sizes, bytes and how long it held the owner), and the
    landings' time account."""
    decisions: dict[str, int] = {}
    resizes = []
    account = None
    complete = []
    for text in result.output():
        if (start := text.find(EVENT)) < 0:
            continue
        event = json.loads(text[start + len(EVENT):])
        message = event["message"]
        if message.startswith(LANDINGS):
            account = message.removeprefix("expert ")
        elif message.startswith(COMPLETE):
            complete.append("  " + message)
        elif message == "expert bank growth decision":
            key = f"{event.get('holding')} {event.get('outcome')}"
            decisions[key] = decisions.get(key, 0) + 1
        elif message in ("memory grown", "memory released"):
            change = "grown" if message == "memory grown" else "released"
            amount = event.get("grown", event.get("released"))
            # A growth joins slot by slot: its `prepared` is its first slot's join, its
            # `installed` its last's, each microseconds before the event.
            joined = (message == "memory grown" and all(
                event.get(key) is not None for key in ("decided_before", "prepared_before", "installed_before")))
            resizes.append(f"  {event.get('holding')} {change} {event.get('from')} → {event.get('to')}"
                           + ("" if amount is None else f" ({amount / 1e9:.2f} GB)")
                           + ("" if event.get("micros") is None else f" in {event['micros'] / 1e6:.2f} s")
                           + ("" if not joined else
                              f", first slot joined {(event['decided_before'] - event['prepared_before']) / 1e6:.3f} s"
                              f" and last {(event['decided_before'] - event['installed_before']) / 1e6:.3f} s"
                              " after its decision")
                           + ("" if event.get("refused") is None else f", cut short: {event['refused']}"))
    lines = complete
    if decisions:
        lines.append("  growth decisions " + ", ".join(f"{key} ×{count}" for key, count in sorted(decisions.items())))
    lines += resizes
    if account is not None:
        lines.append(f"  {account}")
    return lines


ESTIMATE_FIELDS = ("slots", "tok_s", "ratio", "record.decode_steps")


def _estimate(estimate: dict | None) -> str:
    """What assessment estimates the cell at, from headers and the machine's figures, against the
    window's measured mean step, each per sequence."""
    if estimate is None:
        return "  estimate not recorded by this build's harness"
    if "unavailable" in estimate:
        return f"  estimate unavailable: {estimate['unavailable']}"
    if missing := lacking(estimate, *ESTIMATE_FIELDS):
        return unrecorded("estimate", missing)
    return (f"  estimate {estimate['tok_s']:.1f} tok/s at {estimate['slots']} slots · measured/estimate "
            f"{estimate['ratio']:.3f} (from a record of {estimate['record']['decode_steps']} decode steps)")


BAR_FIELDS = ("form", "step_ms", "tok_s", "bar_ms", "window.capacity_per_step",
              "window.compulsory_per_step", "frontier_ms", "misses_per_step.belady", "misses_per_step.ranking",
              "misses_per_step.live", "misses_per_step.design", "misses_per_step.implementation", "gaps", "router")


def _bar(bar: dict | None, bank: dict | None) -> list[str]:
    """The cell's performance bar (the harness's `bar`): the share of experts the bank holds, the
    measured step, the ceiling (Bélády over the window the cell timed, its compulsory misses priced)
    and the online frontier, each × the resident step; the window's misses a step of Bélády (its
    compulsory share), the ranking's ideal replay and the run, with the design and implementation gaps; a unified cell's terms and gap split;
    the gaps by the model's terms; and the streamed route's device time against the resident router's."""
    if bar is None:
        return ["  bar not recorded by this build's harness"]
    if "unavailable" in bar:
        return [f"  bar unavailable: {bar['unavailable']}"]
    if missing := lacking(bar, *BAR_FIELDS):
        return [unrecorded("bar", missing)]
    ms, parts, misses, window = bar["step_ms"], bar["bar_ms"], bar["misses_per_step"], bar["window"]
    resident = parts["resident"]
    times = lambda step_ms: f"{resident / step_ms:.3f}× resident ({step_ms:.3f} ms)"
    share = "unknown" if not bank else f"{100 * bank['slots'] / bank['experts']:.1f}% of experts resident"
    lines = [
        (f"  {bar['form']}: {share} · measured {times(ms['measured'])} · ceiling {times(ms['bar'])} · "
         f"frontier {times(bar['frontier_ms'])}"
         + (f" · reachable {times(bar['reachable_ms'])}" if bar.get("reachable_ms") else "")),
        (f"  window misses/step: Bélády {misses['belady']:.1f} (compulsory {window['compulsory_per_step']:.1f}) · "
         f"ranking {misses['ranking']:.1f} · "
         f"live {misses['live']:.1f} (design {misses['design']:+.1f}, implementation {misses['implementation']:+.1f})"),
    ]
    unified = bar.get("unified")
    if unified:
        split = unified["gap_split_ms"]
        eta = unified["overlap"]
        lines.append(
            f"  unified: η {'unmeasured' if isinstance(eta, dict) else f'{eta:.3f}'} · schedule "
            f"{unified['schedule_ms']:.3f} ms · sustained {unified['sustained_ms']:.3f} ms · gap ms/step: "
            + ", ".join(f"{name.replace('_', ' ')} {value:+.3f}" for name, value in split.items())
        )
    gaps = bar["gaps"]
    if "unavailable" in gaps:
        lines.append(f"  gaps unavailable: {gaps['unavailable']}")
    else:
        design = gaps["design_ms"]
        # Without an all-hit step the model's σ is unmeasured, so its route term is too.
        route = "unmeasured" if design["route"] is None else f"{design['route']:+.3f}"
        total = "none" if design["total"] is None else f"{design['total']:+.3f}"
        lines.append(
            f"  gap ms/step: implementation (measured − model) {gaps['implementation_ms']:+.3f} · design (model − bar) "
            f"{total}: route {route}, exposed {design['exposed']:+.3f}"
        )
    router = bar["router"]
    if "absent" in router:
        lines.append(f"  router per-entry times absent: {router['absent']}")
    else:
        streamed, resident = router["streamed"], router["resident"]
        lines.append(
            f"  router: streamed {streamed['us_per_step']:.1f} µs/step ({streamed['us_per_launch']:.2f} µs/launch) · "
            f"resident {resident['us_per_step']:.1f} µs/step ({resident['us_per_launch']:.2f} µs/launch)"
        )
    return lines


def _decision_warnings(phase: str, detail: dict) -> list[str]:
    """Count and surface any fallback, unranked, or unresolved decisions recorded
    on a step cell or its attribution runs."""
    non_priced_statuses = {"fallback", "unranked", "unresolved", "unknown"}
    counts: dict[str, int] = {}
    receipts: list[dict] = []
    if isinstance(detail.get("execution"), dict):
        receipts.append(detail["execution"])
    attribution = detail.get("attribution") or {}
    for run in step_profile._runs(attribution):
        if isinstance(run.get("execution"), dict):
            receipts.append(run["execution"])
    for receipt in receipts:
        for decision in receipt.get("decisions") or ():
            ranking = decision.get("ranking", "unknown")
            if ranking in non_priced_statuses:
                counts[ranking] = counts.get(ranking, 0) + 1
    if not counts:
        return []
    summary = ", ".join(f"{n} {status}" for status, n in sorted(counts.items()))
    return [f"  {phase} selection decisions · {summary}"]


def _comparison_status(detail: dict) -> tuple[str | None, list[str]]:
    comparison = (detail.get("attribution") or {}).get("comparison")
    if comparison is None:
        if "selection" in detail:
            return "unverified", ["primary vs attribution comparison missing"]
        return None, []
    if not isinstance(comparison, dict):
        return "unverified", ["invalid primary vs attribution comparison"]
    status = comparison.get("status")
    reasons = comparison.get("reasons") if isinstance(comparison.get("reasons"), list) else []
    if status not in {"matched", "different", "unverified"}:
        return "unverified", reasons or ["invalid primary vs attribution comparison status"]
    return status, [str(r) for r in reasons]
def _failed(label: str, result: JobResult) -> list[str]:
    """A harness that exited unmeasured: its exit and last lines."""
    return [f"{label}harness time exited {result.code}", *result.output()[-15:]]


def _tuning(arguments, label: str, result: JobResult) -> tuple[str, bool]:
    """Report actual toolchain work and incomplete preparations."""
    path = result.directory / "tuning.jsonl"
    if not path.exists():
        return f"  {label}formation unrecorded", True
    records = [json.loads(line) for line in path.read_text().splitlines()]
    if not records or any(r.get("work") not in {"prepare", "load", "deferred"} for r in records):
        return f"  {label}missing compiler formation records · VOID", False
    deferred = [str(r["rank"]) for r in records if r["work"] == "deferred"]
    if deferred:
        return f"  {label}preparation deferred for ranks {', '.join(deferred)} · VOID", False
    stats = []
    for work in ("prepare", "load"):
        rows = [r for r in records if r["work"] == work]
        if rows:
            formed = sum(row["programs"] for row in rows)
            compiles = sum(row["compiles"] for row in rows)
            misses = sum(row["load_misses"] for row in rows)
            stats.append(f"{work} {formed} programs, {compiles} compiles, {misses} reload misses")
    if arguments.tuning_replay:
        stats.append("artifact reference verified")
    return f"  {label}formation · {' · '.join(stats)}", True


def _graphs(detail: dict, prefill: dict) -> str:
    """The graphs the window's decode steps and each warm prefill recorded and updated (serving
    records none once every shape it runs has run), and the device's graph budget."""
    missing = lacking(detail, "window.graphs") or lacking(prefill, "graphs", "graph_budget")
    if missing:
        return unrecorded("graphs", missing)
    decode, warm, budget = detail["window"]["graphs"], prefill["graphs"], prefill["graph_budget"]

    def per(counts: dict, unit: str) -> str:
        if counts["units"] == 0:
            return f"no {unit}"
        return (f"{counts['recorded_per_unit']:.2f} recorded, {counts['updated_per_unit']:.1f} updated a {unit} "
                f"(of {counts['units']})")

    return (f"  graphs: decode {per(decode, 'step')} · warm prefill {per(warm, 'prefill')} · budget "
            f"{budget['graphs']} graphs, {budget['launches']} launches, "
            f"{(budget['device_bytes'] + budget['upload_bytes']) / 1e6:.0f} MB")


def _unsteady(detail: dict, prefill: dict) -> tuple[list[str], bool]:
    """The decode windows and warm prefill samples the harness discarded, the expert bank not at
    rest across them (a tier filling, a resize): every figure is of the steady ones. A decode
    window is discarded only once its warm-up ran at rest, so every resize begun across one was
    begun in steady decode, which makes none: the lines, and whether the decode made none."""
    windows = detail.get("window", {}).get("unsteady") or []
    samples = len(prefill.get("unsteady") or [])
    resizes = sum((window.get("moved") or window["warm"])["resizes_begun"] for window in windows)
    lines = [f"  discarded, the bank not at rest: {len(windows)} decode windows, {samples} warm prefill samples"]
    if resizes:
        lines.append(f"  {resizes} resizes begun in steady decode, which makes none · FAILED")
    return (lines if windows or samples else []), resizes == 0


def _streamed(arguments, cap: int, result: JobResult, resident: dict | None) -> tuple[list[str], dict, bool]:
    """A streamed cell's lines, measures and validity, against the `resident` cell's decode detail,
    or, streamed only (None), its absolute terms alone."""
    if result.code != 0:
        return _failed(f"streamed {cap}: ", result), {}, False
    if unmeasured := _unmeasured(result, *STREAMED_MEASURED):
        return [f"streamed {cap}: {unmeasured}"], {}, False
    detail, prefill, step_ms, half, prefill_ms, prefill_half = _timed(arguments, result)
    tok_s = 1000 * arguments.sequences / step_ms
    prefill_tok_s = 1000 * prefill["rows"] / prefill_ms
    model = cell(result, "decode").get("model") or {}
    # Each load runs its own tuning, so equal tokens are evidence, unequal ones not by
    # themselves a defect: `kl --weight-cap` compares the loads at the defaults.
    if resident is None:
        tokens = "tokens not compared (no resident cell)"
    elif lacking(detail, "selected_sha256") or lacking(resident, "selected_sha256"):
        tokens = "tokens not recorded"
    else:
        tokens = "same tokens" if detail["selected_sha256"] == resident["selected_sha256"] else "other tokens"
    # A streamed step's times are heavy-tailed (a step that misses waits on reads), so its
    # throughput is the window's mean step, which the model predicts, beside the median.
    mean_ms = detail["window"]["wall_ms_per_step"]
    resident_mean_ms = (None if resident is None or lacking(resident, "window.wall_ms_per_step")
                        else resident["window"]["wall_ms_per_step"])
    mean_tok_s = 1000 * arguments.sequences / mean_ms
    against = "" if resident_mean_ms is None else f"{resident_mean_ms / mean_ms:.3f}× resident · "
    lines = [
        (f"streamed {cap} · mean {mean_ms:.3f} ms · {mean_tok_s:.1f} tok/s · "
         f"{against}median {step_ms:.3f} ms (±{half:.3f}) · "
         f"{tok_s:.1f} tok/s · prefill {prefill_tok_s:.0f} tok/s · {tokens}"),
        *_idle(detail),
    ]
    if resident is None:
        lines.append("  model not priced: streamed only, no resident cell")
    elif not model:
        # A load that holds every expert streams nothing, so it has no model.
        lines.append("  model none: the load streams no expert")
    elif "unavailable" in model:
        lines.append(f"  model unavailable: {model['unavailable']}")
    elif missing := lacking(model, *MODEL_FIELDS) or (["window.wall_ms_per_step (resident)"] if resident_mean_ms is None else []):
        lines.append(unrecorded("model", missing))
    else:
        shares = model["miss_shares"]
        overhead_ms = model["figures"]["overhead_ms"]
        # Without an all-hit step, σ is unmeasured and the model prices its
        # step on the resident step alone.
        all_hit = ("no all-hit step, σ unmeasured: the model's step on C alone" if overhead_ms is None else
                   f"all-hit {(resident_mean_ms + overhead_ms) / resident_mean_ms:.3f}× resident")
        predicted = f"{model['predicted_tok_s']:.1f} tok/s · measured/model {model['ratio']:.3f}"
        # A window without misses has no shares of them.
        missed = ("" if shares["reading"] is None else
                  f" (reading {shares['reading']:.3f}, "
                  f"unanticipated {shares['unanticipated']:.3f})")
        lines.append(
            f"  model {predicted} · {model['misses_per_step']:.1f} misses/step{missed} · "
            f"{model['all_hit_steps']}/{model['window_steps']} all-hit steps, {all_hit}"
        )
        lines += _hints(detail)
        lines += _lines(model["figures"])
    lines += _bank(result)
    # What a growth begun during the window has joined of the host tier as it ends.
    host = ((detail.get("expert_bank") or {}).get("residency") or {}).get("host")
    if host is not None:
        lines.append(f"  host tier at the window's end: {host['slots']} of {host['ceiling']} host slots, "
                     f"{host['bytes'] / 1e9:.2f} GB")
    decode = cell(result, "decode")
    if model and resident is not None:
        lines += _bar(decode.get("bar"), detail.get("expert_bank"))
    if model:
        lines.append(_estimate(decode.get("estimate")))
    # The OS's count of the expert stacks' pages the file cache held as the measured steps
    # began and ended: any is a read served from the cache, and voids the cell.
    served = decode.get("cache_served")
    if lacking(detail, *PAGE_FIELDS):
        lines.append(unrecorded("expert pages", lacking(detail, *PAGE_FIELDS)))
    elif detail["expert_pages"] is not None:
        pages = detail["expert_pages"]
        lines.append(f"  expert pages cached {pages['cached_before']} before, {pages['cached_after']} after, "
                     f"of {pages['pages']}" + (" · VOID: its reads were served from the file cache" if served else ""))
    lines += _group(prefill.get("group"))
    unsteady, steady = _unsteady(detail, prefill)
    lines += unsteady
    lines.append(_graphs(detail, prefill))
    tuning, tuned = _tuning(arguments, f"streamed {cap} ", result)
    lines.append(tuning)
    measures = {
        f"{harness.streamed(cap)} mean_step_ms": Measure(mean_ms, "ms", None, lower_is_better=True),
        f"{harness.streamed(cap)} step_ms": Measure(step_ms, "ms", half, lower_is_better=True),
        f"{harness.streamed(cap)} prefill_ms": Measure(prefill_ms, "ms", prefill_half, lower_is_better=True),
    }
    # A cell is void when its record says its reads were cache-served, or its tuning stopped
    # at its budget; it fails when its bank resized in steady decode.
    return lines, measures, not served and tuned and steady


def _idle(detail) -> list[str]:
    """The decode window's device time a step, busy and idle, and the idle by cause: between
    runs (host before a submission's commit, queued after) and at timeline boundaries, where
    a run was divided (Vulkan's parks and publications): held on the host until the next queue
    submission was handed over, then awaiting the data its gate's answer landed, the keeper's
    answer latency, or a plain signal, then starting in the driver and device."""
    if lacking(detail, "window.device_busy_ms_per_step", "window.idle"):
        return []
    window = detail["window"]
    between, at = window["idle"]["between_runs"], window["idle"]["at_boundaries"]
    lines = [f"  device busy {window['device_busy_ms_per_step']:.3f} ms, idle "
             f"{window['device_idle_ms_per_step']:.3f} ms a step: between runs {between['ms_per_step']:.3f} "
             f"(host {between['host_ms_per_step']:.3f}, queued {between['queued_ms_per_step']:.3f}), "
             f"at boundaries {at['ms_per_step']:.3f}"]
    phases = between.get("host_by_phase_ms_per_step", {})
    if phases:
        lines.append("  host idle between runs by the harness thread's phase: "
                     + ", ".join(f"{phase} {ms:.3f}" for phase, ms in phases.items()) + " ms")
    if at["per_step"]:
        parks = ", ".join(f"{park} {ms:.3f}" for park, ms in at.get("awaiting_data_by_park_ms_per_step", {}).items())
        lines.append(f"  idle at {at['per_step']:.1f} boundaries a step: held {at['held_ms_per_step']:.3f}, "
                     f"awaiting data {at['awaiting_data_ms_per_step']:.3f}"
                     + (f" ({parks})" if parks else "") + ", answer latency "
                     f"{at['answer_latency_ms_per_step']:.3f}, awaiting signal {at['awaiting_signal_ms_per_step']:.3f}, "
                     f"starting {at['starting_ms_per_step']:.3f} (submitting {at['submitting_ms_per_step']:.3f}) ms")
        layers = sorted(at.get("awaiting_data_by_layer_ms_per_step", []), key=lambda entry: -entry["ms_per_step"])
        if layers:
            lines.append("  awaiting data by park and layer, largest first: " + ", ".join(
                f"{entry['park']} {entry['layer']} {entry['ms_per_step']:.3f}" for entry in layers[:SHOWN]) + " ms")
    return lines


RATIO = "× resident"


def _streamed_only(arguments, results: dict[str, JobResult]) -> Answer:
    """The streamed cells' absolute terms, no resident cell timed; a ratio to one among them is
    an invariant violated, never shown."""
    measure = results["measure"]
    if measure.code != 0:
        return Answer((f"the measurement exited {measure.code}", *measure.output()[-15:]), False)
    lines = ["streamed only: no resident cell timed; absolute streamed terms",
             *(line[line.find(UNMEASURED):] for line in measure.output() if UNMEASURED in line)]
    if arguments.untimed:
        lines.insert(0, "UNTIMED (no thermal gate): the times below are not judged")
    measures, ok = {}, True
    for cap in arguments.weight_cap:
        streamed_lines, streamed_measures, valid = _streamed(arguments, cap, results[harness.streamed(cap)], None)
        lines += streamed_lines
        measures.update(streamed_measures)
        ok = ok and valid
    if ratios := [line for line in lines if RATIO in line]:
        raise AssertionError(f"step --streamed-only: a ratio to a resident cell it never timed: {ratios[0]!r}")
    return Answer(tuple(lines), ok, measures)


def _experiment(arguments, result: JobResult) -> Answer:
    """Report only synchronized observations. No Measure can enter an A/B result."""
    if result.code != 0:
        return Answer(tuple(_failed("experiment ", result)), False)
    record = json.loads((result.directory / "result.json").read_text())
    objective = "feasible_step_experiment"
    measurement = record.get("measurements", {})
    experiment = measurement.get("experiment", {})
    if (record.get("tool") != "harness.time.step_experiment" or set(measurement) != {"experiment"}
            or experiment.get("objective") != objective or not experiment.get("plan")):
        return Answer(("missing isolated feasible step experiment record",), False)
    cells = experiment.get("cells", [])
    if [cell.get("phase") for cell in cells] != ["prefill", "decode"]:
        return Answer(("expected one prefill and one decode experiment",), False)
    evidence = []
    for cell in cells:
        receipt = cell.get("detail", {}).get("execution", {})
        programs = receipt.get("programs", [])
        steps = [s for s in receipt.get("steps", []) if s.get("family") and s.get("calls")]
        if (cell.get("concurrency") != arguments.sequences or receipt.get("objective") != objective
                or not programs or not steps or (cell["phase"] == "decode" and len(steps) != arguments.steps)
                or any(program.get("submissions", 0) <= 0 for program in programs)):
            return Answer((f"missing {cell['phase']} experiment execution evidence",), False)
        evidence.append(f"{cell['phase']} {len(steps)} steps, {len(programs)} programs")
    prefill, detail = (cell["detail"] for cell in cells)
    steps = detail.get("steps", [])
    samples = prefill.get("samples_ms", [])
    intervals = [step.get("interval_ms") for step in steps[1:]]
    if (cells[1].get("mode") != "plain" or detail.get("lookahead") is not False
            or len(steps) != arguments.steps or len(samples) != arguments.prefill_samples
            or not intervals or not samples or not all(
                isinstance(ms, (float, int)) and math.isfinite(ms) and ms > 0
                for ms in [*intervals, *samples, prefill.get("rows")])):
        return Answer(("incomplete synchronized experiment timing",), False)
    _, _, ms, half, pre_ms, pre_half = _intervals(detail, prefill)
    unsteady, steady = _unsteady(detail, prefill)
    return Answer((
        f"Feasible step experiment · {arguments.template.name} × {arguments.sequences} · synchronized · no optimized performance claim",
        f"  prefill {pre_ms:.3f} ± {pre_half:.3f} ms · {1000 * prefill['rows'] / pre_ms:.1f} tok/s",
        f"  decode {ms:.3f} ± {half:.3f} ms/step · {1000 * arguments.sequences / ms:.1f} tok/s",
        f"  execution receipts in step/result.json · {' · '.join(evidence)}",
        *unsteady,
    ), steady)


def answer(arguments, results: dict[str, JobResult]) -> Answer:
    for name, job in results.items():
        if job.code != 0 or name == "measure":
            continue
        try:
            measured = json.loads((job.directory / "result.json").read_text())["measurements"]
            step_profile.validate(measured, getattr(arguments, "attribution", None))
        except (KeyError, ValueError, TypeError, OSError, AttributeError) as error:
            return Answer((f"{name} invalid step profile · {error}",), False)
    if _experimental(arguments):
        return _experiment(arguments, results["step"])
    if arguments.tuning_record:
        run = next(iter(results.values())).directory.parent
        shutil.copyfile(run / harness.PINS.removeprefix("{runs}/"), arguments.tuning_record)
    if arguments.streamed_only:
        return _streamed_only(arguments, results)
    # A record the run's placement accepted (`_accept_resident`), else the run's own resident step.
    result = results["step"] if arguments.resident is None else _recorded_step(arguments)
    if result.code != 0:
        return Answer(tuple(_failed("", result)), False)
    if unmeasured := _unmeasured(result):
        return Answer((unmeasured,), False)
    detail, prefill, step_ms, half, prefill_ms, prefill_half = _timed(arguments, result)
    entries = _entries(detail)
    prefill_entries = _entries(prefill)
    launches = (
        round(sum(row["launches_per_step"] for row in entries))
        if isinstance(entries, list) and entries
        else None
    )
    together = f" × {arguments.sequences}" if arguments.sequences > 1 else ""
    tok_s = 1000 * arguments.sequences / step_ms
    cold = "" if lacking(prefill, "cold_ms") else f" · cold {prefill['cold_ms']:.1f} ms"
    lines = [
        (f"step {arguments.template.name}{together} · {step_ms:.3f} ms (±{half:.3f}, ±{100 * half / step_ms:.1f}%) · "
         f"{tok_s:.1f} tok/s" + (f" · {launches} launches" if launches is not None else "")),
        (f"prefill {arguments.template.name} · {prefill_ms:.1f} ms (±{prefill_half:.1f}, "
         f"±{100 * prefill_half / prefill_ms:.1f}%) · {1000 * prefill['rows'] / prefill_ms:.0f} tok/s{cold}"),
        *_idle(detail),
    ]
    if arguments.resident is not None:
        lines.insert(0, f"resident step recorded by run {arguments.resident}, not timed again")
    unsteady, steady = _unsteady(detail, prefill)
    lines += unsteady
    lines.append(_graphs(detail, prefill))
    if arguments.untimed:
        # Run without the thermal gate: its times are not a measurement.
        lines.insert(0, "UNTIMED (no thermal gate): the times below are not judged")
    tuning, ok = _tuning(arguments, "resident ", result)
    ok = ok and steady
    lines += _decision_warnings("decode", detail)
    lines += _decision_warnings("prefill", prefill)
    decode_cmp_status, decode_cmp_reasons = _comparison_status(detail)
    prefill_cmp_status, prefill_cmp_reasons = _comparison_status(prefill)
    for phase_label, status, reasons in (
        ("decode", decode_cmp_status, decode_cmp_reasons),
        ("prefill", prefill_cmp_status, prefill_cmp_reasons),
    ):
        if status in {"different", "unverified"}:
            suffix = "".join(f" · {reason}" for reason in reasons)
            lines.append(f"  {phase_label} attribution vs primary · {status}{suffix} · per-entry measures withheld")
    if entries:
        lines += _table("decode entry", entries, "ms/step")
    if prefill_entries:
        lines += _table("prefill entry", prefill_entries, "ms")
    measures = {
        "step_ms": Measure(step_ms, "ms", half, lower_is_better=True),
        "prefill_ms": Measure(prefill_ms, "ms", prefill_half, lower_is_better=True),
    }
    for prefix, rows, cmp_status in (
        ("entry", entries, decode_cmp_status),
        ("prefill entry", prefill_entries, prefill_cmp_status),
    ):
        if cmp_status in {"different", "unverified"}:
            continue
        for row in rows if isinstance(rows, list) else ():
            if row.get("status", "timed") != "timed":
                continue
            measures[f"{prefix} {row['entry']}"] = Measure(row["device_ms_per_step"], "ms", None, True)
    if arguments.weight_cap:
        measure = results["measure"]
        if measure.code != 0:
            return Answer((f"the measurement exited {measure.code}", *measure.output()[-15:]), False)
        lines += [line[line.find(UNMEASURED):] for line in measure.output() if UNMEASURED in line]
    for cap in arguments.weight_cap or ():
        streamed_lines, streamed_measures, valid = _streamed(arguments, cap, results[harness.streamed(cap)], detail)
        lines += streamed_lines
        measures.update(streamed_measures)
        ok = ok and valid
    if arguments.cold:
        warm = results["warm"]
        if warm.code != 0:
            return Answer(tuple(_failed("warm ", warm)), False)
        loads = {phase: _load_ms(result) for phase, result in (("cold", result), ("warm", warm))}
        lines.insert(0, f"load cold {loads['cold'] / 1000:.2f} s · warm {loads['warm'] / 1000:.2f} s")
        measures.update({f"{phase}_load_ms": Measure(ms, "ms", None, True) for phase, ms in loads.items()})
    lines += [_digests(result, detail), tuning]
    return Answer(tuple(lines), ok, measures)


def _load_ms(result: JobResult) -> float:
    """The wall time of a step job's load, as its record holds it."""
    return json.loads((result.directory / "result.json").read_text())["measurements"]["load"]["wall_ms"]


INSTRUMENT = Instrument(
    name="step",
    kind="speed",
    question="How fast is the model's step on this template (prefill and decode), and per entry?",
    observable="decode step time with per-entry attribution",
    selectors=("backend", "host", "build", "model", "template", "purpose", "estimate"),
    configure=configure,
    plan=plan,
    answer=answer,
    comparable=True,
    alternate=alternate,
)
