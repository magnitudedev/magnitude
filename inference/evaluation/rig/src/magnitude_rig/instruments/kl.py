"""`kl`: how far is one build's model from the float32 reference, on one template? The harness
`logits` on the host's kernel cache over the template (its lane 0, sized to its context), then
`magnitude-references kl` against the host's cached reference, keyed by the template, the model
and the rendered prompt's digest, built when missing (the reference is the slow part the first
time; it is cached for every later run and build).

`mrig ab kl` runs both builds on the base's tuning (`harness`), each rendering the template
itself, judges the candidate against the base with a paired interval, and says whether the two
builds' outputs are identical. Builds that render the template to other tokens are not
comparable, and the judgement refuses them.

`--selection TRACE` asks what a tuning selection costs in precision: the build runs every unit
at its declared default, then the configurations one load of the trace chose (on the same
tokens), and the selection is judged against the defaults as a candidate against a base, beside
what the trace states of each chosen unit's precision (its error in the rounding steps that
govern its admission, squared: a dimensionless contribution relative to resolution noise, not
a predicted KL). Under `ab` with a selection, both builds run the selection.

`--yardstick-perturbed SEED [SEED ...]` judges the build by the precision system's storage-resolution
bar (D11, `inference/docs/precision.md`: the reference over its stored values moved one step, one draw
per seed, built and cached beside the reference): the rig passes the seeds to the references' judgement,
shows its `resolution` summary as it gives it, and answers by its `within` alone, so the rule and its
summary change without the rig.

`--checkpoint DIR` asks it of a whole GGUF set the host already holds in DIR, in place of a catalog model
(a model no rig host can fetch whole): nothing is fetched, converted or copied, the set is read where it
lies (`host/checkpoint.py` writes its acquisition object, naming it by its bytes), and the run is judged by
the storage-resolution bar, so it takes `--yardstick-perturbed`. It asks the uncapped load against the
reference; a model that does not fit its device streams.

`--weight-cap BYTES` (repeatable) asks whether streaming the experts changes only where they
live: the uncapped load's logits and each streamed load's (its experts read from storage,
`fresh`), each rendering the same template, every entry at its declared default. A streamed load
whose logits equal the uncapped load's, bit for bit, passes. One whose logits differ fails with
where they part: the rows that differ, the first of them, the largest difference, and its KL
against its base (mean, p99 and max over the rows) and top-1 agreement. A non-finite logit in
either load fails it. A float32 reference of the whole model does not say where two loads
diverge, so none is read. The template's context sizes the prompt: a few hundred tokens already
miss at every streamed layer of a bank below its experts.

Each streamed load must also have missed at every streamed layer, or it did not ask the
question; a load that held its experts whole streamed nothing.

A load whose CPU site served misses computed them in the site's own arithmetic, which its
qualification admitted against α, not exact: its logits are not held to equality, only reported
against its base (KL and top-1). So is any load against a base whose own site served misses: an
uncapped load that does not fit its device streams too, so the answer says whether its base held
its experts whole or streamed, and how. `--without-site` judges such loads on a discrete device:
the base, and beside each streamed load the same load, under a numerical profile that approves no
CPU site, so neither requests nor uses a site verdict and every miss on either side is the
device's. That load's logits must equal the base's, its site serving nothing, and the other's site
must have served misses (its stored verdict admitted it). Without it, a sited load's question is
unanswered, which fails.

`--between` with two `--weight-cap`s asks the same for a model no uncapped load fits: the
second streamed load against the first.

`--repeat PASSES` under one `--weight-cap`, without `--between` or `--without-site`, asks whether
one load gives one answer: PASSES passes over the template on one load, the file left in the page
cache, each compared with the first.
"""

import argparse
import dataclasses
import json
import math
from pathlib import Path

from .. import templates
from ..engine import Step, Weights
from ..host.identity import sha256
from . import Answer, Instrument, JobResult, Pairing, Plan, environment, harness, held
from .assess import priced

REFERENCES = "{venv}/bin/magnitude-references"
# Plain `mrig kl` without `--yardstick-perturbed` or `--report-only` fails on catastrophic
# divergence (mean KL >= CATASTROPHIC_MEAN_KL, non-finite KL, zero positions, or top1_agreement == 0).
CATASTROPHIC_MEAN_KL = 1.0
BUILDS = (
    harness.BUILD,
    environment("references", "--package", "magnitude-references"),
)


def _trace(text: str) -> Path:
    """A tuning trace, or the run directory holding one."""
    path = Path(text)
    trace = path / "tuning.jsonl" if path.is_dir() else path
    if not trace.is_file():
        raise argparse.ArgumentTypeError(f"{trace} is not a tuning trace")
    return trace


# Each pass's logits against the first's, row by row, each printed then removed from the host:
# whether any row differs at all, where the first does, and the top-two margin where a row's top
# token moved.
REPEATS = (
    "import json, os, sys\n"
    "import numpy\n"
    "run, passes = sys.argv[1], int(sys.argv[2])\n"
    "vocabulary = json.load(open(run + '/logits.json'))['vocabulary']\n"
    "rows = lambda path: numpy.memmap(path, dtype='f4', mode='r').reshape(-1, vocabulary)\n"
    "a = rows(run + '/logits.f32')\n"
    "assert len(a) > 0, 'repeats: empty logits'\n"
    "for index in range(1, passes):\n"
    "    path = f'{run}/logits-{index}.f32'\n"
    "    b = rows(path)\n"
    "    assert a.shape == b.shape, f'repeats: pass {index} shape mismatch: {a.shape} vs {b.shape}'\n"
    "    differs = numpy.flatnonzero(numpy.any(a != b, axis=1))\n"
    "    moved = numpy.flatnonzero(numpy.argmax(a, axis=1) != numpy.argmax(b, axis=1))\n"
    "    margins = [float(numpy.diff(numpy.sort(a[row])[-2:])[0]) for row in moved]\n"
    "    print(json.dumps({'pass': index, 'rows': len(a), 'differing': int(differs.size),\n"
    "                      'first_differing': int(differs[0]) if differs.size else None,\n"
    "                      'largest': float(numpy.abs(a - b).max()), 'top_moved': moved.tolist(), 'margins': margins}))\n"
    "    del b\n"
    "    os.unlink(path)\n"
)


# A streamed load's comparison with its base on the host: whether the logits are equal bit for bit,
# and where not, the rows that differ, the first and the largest difference, and the candidate's
# KL against its base (mean, p99 and max over the rows) and top-1 agreement; the rows of each load
# holding a non-finite logit, the first of them, which no difference or KL covers; beside each
# load's expert misses. The candidate's logits are then removed, and the base's unless a later
# comparison reads them (`keep`).
COMPARE = (
    "import json, os, sys\n"
    "import numpy\n"
    "base, candidate, output, keep = sys.argv[1:5]\n"
    "header = json.load(open(os.path.join(base, 'logits.json')))\n"
    "rows = lambda run: numpy.memmap(os.path.join(run, 'logits.f32'), dtype='<f4', mode='r').reshape(-1, header['vocabulary'])\n"
    "a, b = rows(base), rows(candidate)\n"
    "assert len(a) == len(b) > 0, f'compare: row count mismatch or empty logits: base={len(a)}, candidate={len(b)}'\n"
    "differing, unfinished, largest, kl, agree = [], {'base': [], 'candidate': []}, 0.0, [], 0\n"
    "logsoftmax = lambda x: x - (numpy.log(numpy.exp(x - x.max(axis=1, keepdims=True)).sum(axis=1, keepdims=True)) + x.max(axis=1, keepdims=True))\n"
    "for start in range(0, len(a), 64):\n"
    "    x, y = a[start:start + 64], b[start:start + 64]\n"
    "    differing += (numpy.flatnonzero((x.view('<u4') != y.view('<u4')).any(axis=1)) + start).tolist()\n"
    "    finite = {'base': numpy.isfinite(x).all(axis=1), 'candidate': numpy.isfinite(y).all(axis=1)}\n"
    "    for load, held in finite.items():\n"
    "        unfinished[load] += (numpy.flatnonzero(~held) + start).tolist()\n"
    "    both = finite['base'] & finite['candidate']\n"
    "    if not both.any():\n"
    "        continue\n"
    "    x, y = x[both].astype(numpy.float64), y[both].astype(numpy.float64)\n"
    "    largest = max(largest, float(numpy.abs(x - y).max()))\n"
    "    p, q = logsoftmax(x), logsoftmax(y)\n"
    "    kl += (numpy.exp(p) * (p - q)).sum(axis=1).tolist()\n"
    "    agree += int((x.argmax(axis=1) == y.argmax(axis=1)).sum())\n"
    "kl = numpy.maximum(numpy.array(kl), 0.0)\n"
    "first = min(unfinished['base'] + unfinished['candidate'], default=None)\n"
    "experts = json.load(open(os.path.join(candidate, 'logits.json')))['experts']\n"
    "summary = {'rows': len(a), 'differing': len(differing), 'largest': largest,\n"
    "           'first': header['rows'][differing[0]] if differing else None, 'experts': experts,\n"
    "           'base_experts': header['experts'],\n"
    "           'nonfinite': {'base': len(unfinished['base']), 'candidate': len(unfinished['candidate']),\n"
    "                         'first': None if first is None else header['rows'][first]},\n"
    "           'kl': {'mean': float(kl.mean()), 'p99': float(numpy.percentile(kl, 99)), 'max': float(kl.max())} if len(kl) else None,\n"
    "           'top1': agree / len(kl) if len(kl) else None}\n"
    "json.dump(summary, open(output, 'w'))\n"
    "del a, b\n"
    "os.unlink(os.path.join(candidate, 'logits.f32'))\n"
    "if keep != 'keep':\n"
    "    os.unlink(os.path.join(base, 'logits.f32'))\n"
)


def configure(parser: argparse.ArgumentParser) -> None:
    held.option(parser, " (with --yardstick-perturbed)")
    parser.add_argument("--numerical-qualification", action="store_true",
                        help="judge only the recorded uncached execution against the same reference bar, "
                             "without a performance or tuning claim")
    parser.add_argument("--references-only", action="store_true",
                        help="build and cache the references (the reference and each --yardstick-perturbed draw) of the "
                        "template's rendered tokens and judge no build: the passes that depend only on the model's "
                        "stored values, done before any build is final")
    parser.add_argument("--profile-references", action="store_true",
                        help="time each batch of the reference builds it starts: wall, read and dequantize seconds")
    parser.add_argument("--yardstick-perturbed", type=int, nargs="+", metavar="SEED",
                        help="judge by the storage-resolution bar of these seeds' draws (the references' `resolution`)")
    parser.add_argument("--selection", type=_trace, metavar="TRACE",
                        help="verify a trace's compiler artifact identities and compare repeated logits")
    parser.add_argument("--load", type=int, default=1, help="which device formation record of the trace (default 1)")
    parser.add_argument("--unit", help="select only the units matching this (any part of `entry [bindings] {statics}`)")
    parser.add_argument("--weight-cap", type=int, action="append", metavar="BYTES",
                        help="whether streaming under this weight cap changes the logits (repeatable)")
    parser.add_argument("--without-site", action="store_true",
                        help="with --weight-cap on a discrete device: each streamed load also under a profile that "
                             "approves no CPU site, every miss on the GPU, which must equal the uncapped load")
    parser.add_argument("--between", action="store_true",
                        help="with two --weight-cap: the second streamed load against the first, for a model "
                             "no uncapped load fits")
    parser.add_argument("--repeat", type=int, metavar="PASSES",
                        help="under one --weight-cap: whether PASSES passes on one load, one row a step, give the "
                             "same logits, the file left in the page cache: where they part, and the margin there")
    parser.add_argument("--report-only", action="store_true",
                        help="report KL against the reference without failing on catastrophic divergence "
                             "(plain kl without --yardstick-perturbed otherwise fails on top-1 agreement == 0 or huge KL)")


def _selecting(arguments) -> tuple[str, ...]:
    return (
        "--tuning-select", f"{{inputs}}/{arguments.selection.name}",
        "--tuning-select-load", str(arguments.load),
        *(("--tuning-select-unit", arguments.unit) if arguments.unit else ()),
    )


def template(arguments) -> Path:
    """The run's template file: the template is its lane 0."""
    return templates.file(arguments.template, 1)


def logits(arguments, *, pinning: tuple[str, ...] = (), weight_cap: int | None = None,
           fresh: bool | None = None) -> Step:
    cache = ("--numerical-qualification",) if getattr(arguments, "numerical_qualification", False) else (
        "--cache-dir", "{engine_cache}/kernels")
    capped = ("--weight-cap", str(weight_cap)) if weight_cap is not None else ()
    return Step("logits", (
        harness.EXECUTABLE, "logits", "--artifacts", "{artifacts}",
        "--template", templates.argument(template(arguments)), "--output", "{run_dir}",
        "--build-identity", "{build_file}", *cache,
        "--device", arguments.backend, *pinning, *capped,
    ), fresh=weight_cap is not None if fresh is None else fresh)  # fmt: skip


def render(arguments) -> Step:
    return Step("render", (
        harness.EXECUTABLE, "render", "--artifacts", "{artifacts}",
        "--template", templates.argument(template(arguments)), "--output", "{run_dir}",
    ))  # fmt: skip


def judge(arguments, logits_run: str, *, base: str | None = None) -> Step:
    """The judgement of `logits_run` against the reference (and `base`, and the storage-resolution
    bar where the run names its seeds), which then removes the logits it read from the host."""
    extra = (("--base", f"{{runs}}/{base}") if base else ()) + (() if arguments.yardstick_perturbed is None
         else ("--yardstick-perturbed", *map(str, arguments.yardstick_perturbed)))
    return Step("kl", (
        REFERENCES, "kl", "--logits", f"{{runs}}/{logits_run}", *extra,
        *(("--numerical-qualification",) if arguments.numerical_qualification else ()),
        "--artifacts", "{artifacts}", "--build-identity", "{build_file}",
        "--cache", "{root}/references", "--output", "{run_dir}/kl.json",
    ))  # fmt: skip


def _repeated(arguments) -> tuple[tuple[str, Step], ...]:
    """`--repeat`'s passes on one load under the one cap, a row a step as a service decodes, the
    file left where the page cache holds it, then each pass against the first."""
    (cap,) = arguments.weight_cap
    step = logits(arguments, pinning=("--tuning-defaults",), weight_cap=cap, fresh=False)
    passes = dataclasses.replace(step, argv=(*step.argv, "--batch", "1", "--passes", str(arguments.repeat)))
    return (("passes", passes),
            ("repeats", Step("repeats", ("{venv}/bin/python", "-c", REPEATS, "{runs}/passes", str(arguments.repeat)))))


# The numerical profile under which a streamed load approves no CPU site (the standard α), which
# the `profile` job writes on the host.
UNSITED = "{runs}/profile/unsited.json"
UNSITED_PROFILE = Step("profile", ("{python}", "-c", "import json, sys; json.dump({'cpu_sites': False}, open(sys.argv[1], 'w'))",
                                   "{run_dir}/unsited.json"))


def _loads(arguments) -> tuple[str | None, list[tuple[str, int, bool]]]:
    """The base's cap (none: the uncapped load) and each streamed load compared with it: its run,
    cap and whether its profile approves a CPU site."""
    base, *capped = arguments.weight_cap if arguments.between else (None, *arguments.weight_cap)
    loads = [(harness.streamed(cap), cap, True) for cap in capped]
    if arguments.without_site:
        loads += [(f"unsited-{cap}", cap, False) for cap in capped]
    return base, loads


def _capped(arguments) -> tuple[tuple[str, Step], ...]:
    """`--weight-cap`'s loads at the defaults, each rendering the template as its base does (the
    uncapped load, or under `--between` the first streamed load), then each one's comparison with
    its base. Under `--without-site` the base approves no CPU site either, so every miss it
    takes, where it does not fit its device, is the device's."""
    defaults = ("--tuning-defaults",)
    unsited = ("--numerical-profile", UNSITED)
    base, loads = _loads(arguments)
    base_run = "logits" if base is None else harness.streamed(base)
    jobs = [("profile", UNSITED_PROFILE)] if arguments.without_site else []
    jobs.append((base_run, logits(arguments, pinning=(*defaults, *(unsited if arguments.without_site else ())),
                                  weight_cap=base)))
    for run, cap, approved in loads:
        jobs.append((run, logits(arguments, pinning=(*defaults, *(() if approved else unsited)), weight_cap=cap)))
    for index, (run, _, _) in enumerate(loads):
        keep = index + 1 < len(loads)  # a later comparison reads the base's logits
        jobs.append((_compared(run), Step("compare", (
            "{venv}/bin/python", "-c", COMPARE, f"{{runs}}/{base_run}", f"{{runs}}/{run}",
            "{run_dir}/compare.json", "keep" if keep else "drop",
        ))))  # fmt: skip
    return tuple(jobs)


def references(arguments) -> Step:
    """The references of the render's tokens, the draws of the run's seeds beside the reference, cached for the
    judgements that follow."""
    return Step("references", (
        REFERENCES, "obtain", "--rendered", "{runs}/render/rendered.jsonl", "--artifacts", "{artifacts}",
        "--build-identity", "{build_file}", "--cache", "{root}/references", "--logs", "{run_dir}",
        "--output", "{run_dir}/references.json", *(("--profile",) if arguments.profile_references else ()),
        *(("--yardstick-perturbed", *map(str, arguments.yardstick_perturbed)) if arguments.yardstick_perturbed else ()),
    ))  # fmt: skip


def _subject(arguments) -> None:
    """Refuse a run whose subject or bar is not one the instrument asks: a catalog model or a held
    set, a set judged by the storage-resolution bar against the reference, and that bar only
    where a build is judged against the reference."""
    held.subject("kl", arguments)
    capped = bool(arguments.weight_cap) or arguments.repeat is not None  # loads compared with each other, not the reference
    if arguments.numerical_qualification and (
        arguments.references_only or arguments.selection is not None or arguments.unit or arguments.load != 1
        or capped or arguments.between or arguments.without_site or arguments.profile_references or arguments.report_only
    ):
        raise SystemExit("kl: --numerical-qualification requires an uncapped, unpinned reference judgement "
                         "with no timing, comparison or --report-only")
    if arguments.references_only:
        if arguments.selection is not None or capped or arguments.between or arguments.without_site:
            raise SystemExit("kl: --references-only judges no build: it takes no --selection, --weight-cap, --repeat, "
                             "--between or --without-site")
    if arguments.checkpoint is not None:
        if arguments.yardstick_perturbed is None and not arguments.references_only:
            raise SystemExit("kl: --checkpoint is judged by the storage-resolution bar: give --yardstick-perturbed SEED [SEED ...]")
        if arguments.selection is not None or capped or arguments.between or arguments.without_site:
            raise SystemExit("kl: --checkpoint judges the uncapped load against the reference: it takes no --selection, "
                             "--weight-cap, --repeat, --between or --without-site")
    elif arguments.yardstick_perturbed is not None and capped:
        raise SystemExit("kl: --yardstick-perturbed judges against the reference, which --weight-cap and --repeat do not")


def plan(arguments, source, host) -> Plan:
    _subject(arguments)
    if arguments.references_only:
        return Plan(builds=BUILDS, jobs=(*held.jobs(arguments), ("render", render(arguments)),
                                         ("references", references(arguments))),
                    device="device", acquires=held.acquires(arguments), files=(template(arguments),))
    if arguments.checkpoint is not None:
        jobs = (*held.jobs(arguments), ("logits", logits(arguments)), ("kl", judge(arguments, "logits")))
        return priced(Plan(builds=BUILDS, jobs=jobs, device="device", acquires=None, files=(template(arguments),)),
                      not arguments.numerical_qualification, arguments.backend)
    if arguments.between and len(arguments.weight_cap or ()) != 2:
        raise SystemExit("kl: --between compares the loads under exactly two --weight-cap")
    if arguments.without_site and (arguments.between or not arguments.weight_cap):
        raise SystemExit("kl: --without-site compares streamed loads with the uncapped load")
    if arguments.repeat and (arguments.between or arguments.without_site or len(arguments.weight_cap or ()) != 1):
        raise SystemExit("kl: --repeat runs its passes on one load, under exactly one --weight-cap, "
                         "without --between or --without-site")
    if arguments.repeat:
        return priced(Plan(builds=BUILDS, jobs=_repeated(arguments), device="device",
                           acquires=Weights(arguments.model), files=(template(arguments),)), True, arguments.backend)
    if arguments.weight_cap:
        if arguments.selection is not None:
            raise SystemExit("kl: --weight-cap compares loads at the defaults, not a selection")
        jobs = _capped(arguments)
    elif arguments.selection is None:
        jobs = (("logits", logits(arguments)), ("kl", judge(arguments, "logits")))
    else:
        jobs = (
            ("defaults", logits(arguments, pinning=("--tuning-defaults",))),
            ("selected", logits(arguments, pinning=_selecting(arguments))),
            ("kl", judge(arguments, "selected", base="defaults")),
        )
    files = (template(arguments),) + ((arguments.selection,) if arguments.selection else ())
    return priced(Plan(builds=BUILDS, jobs=jobs, device="device", acquires=Weights(arguments.model), files=files),
                  bool(arguments.weight_cap), arguments.backend)


def _failed(results: dict[str, JobResult]) -> Answer | None:
    for name, result in results.items():
        if result.code != 0:
            return Answer((f"{name} exited {result.code}", *result.output()[-15:]), False)
    return None


def _line(label: str, summary: dict) -> str:
    return (
        f"{label}: mean KL {summary['mean_kl']:.5f} · p99 {summary['p99_kl']:.4f} · "
        f"max {summary['max_kl']:.3f} · top-1 {100 * summary['top1_agreement']:.2f}% "
        f"({summary['positions']} positions)"
    )


def _changes(summary: dict) -> tuple[list[str], bool]:
    """The paired judgement's lines, and whether any metric regressed."""
    lines, regressed = [], False
    for change in summary["changes"]:
        low, high = change["interval"]
        lines.append(
            f"  {change['metric']:<16} {change['base']:.5f} → {change['candidate']:.5f} "
            f"({100 * change['relative']:+.1f}%, 95% [{low:+.5f}, {high:+.5f}]) {change['verdict']}"
        )
        regressed |= change["verdict"] == "regressed"
    return lines, regressed


def _selection(arguments, results: dict[str, JobResult]) -> Answer:
    summary = json.loads((results["kl"].directory / "kl.json").read_text())
    selection = json.loads((results["selected"].directory / "selection.json").read_text())
    lines = [
        (f"{arguments.model} · {arguments.template.name} · "
         f"{len(selection)} compiler artifacts verified from record {arguments.load}"),
        _line("normal run vs reference", summary["base"]),
        _line("verified repeat vs reference", summary["build"]),
        _line("repeat vs normal run", summary["between_builds"]),
    ]
    changes, regressed = _changes(summary)
    lines += changes
    for unit in selection[:8]:
        lines.append(f"  rank {unit['rank']} {unit['entry']} · {unit['artifact']} · {unit['precision']}")
    return Answer(tuple(lines), not regressed)


def _at(row: dict) -> str:
    """A scored row's place: its template, lane and position."""
    return f"{row['template']}/{row['lane']}@{row['position']}"


def _compared(run: str) -> str:
    """The job comparing streamed load `run` with its base."""
    return f"compare-{run}"


def _parted(summary: dict) -> str:
    """Where a streamed load's logits part from its base's, and its KL and top-1 against it."""
    first, kl = summary["first"], summary["kl"]
    return (f"logits differ at {summary['differing']} of {summary['rows']} rows, first "
            f"{_at(first)}, largest {summary['largest']:.3g}; "
            f"KL against its base mean {kl['mean']:.3g}, p99 {kl['p99']:.3g}, max {kl['max']:.3g}, "
            f"top-1 {100 * summary['top1']:.2f}%")


def _held(experts: dict | None) -> str:
    """How a load held its experts: whole, or streamed with its misses."""
    if experts is None:
        return "held its experts whole"
    return f"streamed, fewest misses at a streamed layer {experts['least_layer_misses']}, {experts['sited']} sited"


# Whose CPU site served misses, by (the load's, its base's), where either did.
INEXACT = {(True, False): "its CPU site", (False, True): "its base's CPU site", (True, True): "its and its base's CPU sites"}


def _streamed(arguments, results: dict[str, JobResult]) -> Answer:
    """Each streamed load against its base, which the first line says held its experts whole or
    streamed. A load holds when it missed at every streamed layer and its logits are equal, all of
    them finite. A load whose CPU site, or whose base's, served misses is not an equality check
    (the site's arithmetic is admitted against α): it is reported, and holds under
    `--without-site`, whose load approving no CPU site judges its row against a base approving none
    either; there the approved load must have had its site serve misses."""
    base, loads = _loads(arguments)
    summaries = [json.loads((results[_compared(run)].directory / "compare.json").read_text()) for run, _, _ in loads]
    base_experts = summaries[0]["base_experts"]
    base_sited = 0 if base_experts is None else base_experts["sited"]
    assert not arguments.without_site or base_sited == 0, (
        f"the base's CPU site served {base_sited} misses under a profile approving none")
    lines = [f"{arguments.model} · {arguments.template.name} · against {base or 'uncapped'}, "
             f"which {_held(base_experts)}"]
    holds = True
    for (run, cap, approved), summary in zip(loads, summaries):
        label = f"streamed {cap}" + ("" if approved else " approving no CPU site")
        experts = summary["experts"]
        if experts is None:
            lines.append(f"{label}: held its experts whole, so it streamed nothing")
            holds = False
            continue
        least, sited = experts["least_layer_misses"], experts["sited"]
        assert approved or sited == 0, f"{label}: its CPU site served {sited} misses under a profile approving none"
        nonfinite = summary["nonfinite"]
        if nonfinite["base"] or nonfinite["candidate"]:
            first = nonfinite["first"]
            outcome = (f"non-finite logits at {nonfinite['base']} rows of its base and {nonfinite['candidate']} "
                       f"of its own of {summary['rows']}, first {_at(first)}")
            held = False
        else:
            compared = f"equal logits ({summary['rows']} rows)" if summary["differing"] == 0 else _parted(summary)
            if sited or base_sited:
                judged = ("the load approving no CPU site judges it" if arguments.without_site
                          else "unjudged: --without-site judges it")
                outcome = (f"{INEXACT[bool(sited), bool(base_sited)]} served misses in arithmetic admitted "
                           f"against α, so this is not an equality check ({judged}): {compared}")
                held = arguments.without_site
            elif arguments.without_site and approved:
                outcome, held = f"{compared}; its CPU site served no miss, so the site went untested", False
            else:
                outcome, held = compared, summary["differing"] == 0
        lines.append(f"{label}: {outcome}; fewest misses at a streamed layer {least}, {sited} sited")
        holds &= held and least > 0
    return Answer(tuple(lines), holds)


SMOKE_WARNING = "warning: plain smoke KL without --yardstick-perturbed does not authorize performance claims"


def _read_lineage_fields(record: dict) -> tuple[str | None, str | None, str | None]:
    """Extract `(artifact_digest, ledger_digest, routing_mode)` from a summary or logits header."""
    lineage = record.get("lineage") if isinstance(record.get("lineage"), dict) else {}

    def first_str(sources: tuple[dict, ...], keys: tuple[str, ...]) -> str | None:
        for src in sources:
            for key in keys:
                val = src.get(key)
                if isinstance(val, str) and val:
                    return val
        return None

    qualification = record.get("qualification") if isinstance(record.get("qualification"), dict) else {}
    artifact_digest = first_str((lineage, record, qualification), ("artifact_digest", "code_digest"))
    ledger_digest = first_str((lineage, record), ("ledger_digest",))
    routing_mode = first_str((lineage, record), ("routing_mode",))
    return artifact_digest, ledger_digest, routing_mode


def _resolve_lineage(summary: dict, results: dict[str, JobResult]) -> tuple[str | None, str | None, str | None, bool]:
    """Extract and cross-check `(artifact_digest, ledger_digest, routing_mode, mismatch)` across
    the KL summary and the run's `logits.json` lineage receipt. Fails closed on disagreement."""
    sum_artifact, sum_ledger, sum_routing = _read_lineage_fields(summary)
    header_artifact = header_ledger = header_routing = None
    for run_name in ("logits", "candidate-logits", "selected"):
        job = results.get(run_name)
        if job is None:
            continue
        header_path = job.directory / "logits.json"
        if not header_path.is_file():
            continue
        try:
            header = json.loads(header_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(header, dict):
            header_artifact, header_ledger, header_routing = _read_lineage_fields(header)
            break

    mismatch = False
    if sum_artifact and header_artifact and sum_artifact != header_artifact:
        mismatch = True
    if sum_ledger and header_ledger and sum_ledger != header_ledger:
        mismatch = True
    if sum_routing and header_routing and sum_routing != header_routing:
        mismatch = True

    artifact_digest = None if mismatch else (header_artifact or sum_artifact)
    ledger_digest = None if mismatch else (header_ledger or sum_ledger)
    routing_mode = None if mismatch else (header_routing or sum_routing)
    return artifact_digest, ledger_digest, routing_mode, mismatch


def build_numerical_verdict(
    arguments,
    summary: dict,
    results: dict[str, JobResult],
    *,
    passed: bool,
) -> dict:
    """Build the minimal structured `numerical_verdict` for a reference-judged KL report.

    `performance_authorized` is strictly `True` only when `--yardstick-perturbed`
    succeeded with `resolution["within"] is True`, a verified non-null matching
    `artifact_digest`, and verified `routing_mode == "natural"` (never on numerical
    failure, uncalibrated smoke mode, `--report-only`, `--numerical-qualification`,
    missing/mismatched lineage, or unverified routing).
    """
    raw_seeds = getattr(arguments, "yardstick_perturbed", None)
    seeds = [int(seed) for seed in raw_seeds] if raw_seeds else []
    yardstick_perturbed = bool(seeds)
    qualification = bool(getattr(arguments, "numerical_qualification", False))
    report_only = bool(getattr(arguments, "report_only", False))
    uncalibrated_smoke = not yardstick_perturbed

    artifact_digest, ledger_digest, routing_mode, lineage_mismatch = _resolve_lineage(summary, results)
    natural_routing = routing_mode == "natural"
    resolution = summary.get("resolution") if isinstance(summary.get("resolution"), dict) else None
    resolution_within = resolution is not None and resolution.get("within") is True

    performance_authorized = bool(
        passed
        and yardstick_perturbed
        and resolution_within
        and not qualification
        and not report_only
        and artifact_digest is not None
        and not lineage_mismatch
        and natural_routing
    )
    build = summary.get("build") if isinstance(summary.get("build"), dict) else {}
    max_kl = build.get("max_kl")
    ratio = resolution.get("ratio") if resolution else None
    yardstick_ratio = ratio.get("max") if isinstance(ratio, dict) else None
    if uncalibrated_smoke:
        warning = SMOKE_WARNING
    elif qualification:
        warning = "warning: --numerical-qualification does not authorize performance claims"
    elif report_only:
        warning = "warning: --report-only does not authorize performance claims"
    elif not passed or not resolution_within:
        warning = "warning: numerical verification failed; performance claims are not authorized"
    elif lineage_mismatch:
        warning = "warning: mismatched lineage receipt between logits and summary; performance claims are not authorized"
    elif artifact_digest is None:
        warning = "warning: missing non-null artifact_digest in lineage receipt; performance claims are not authorized"
    elif not natural_routing:
        warning = (
            f"warning: routing_mode={routing_mode!r} is not verified 'natural'; "
            "performance claims are not authorized"
        )
    else:
        warning = None
    return {
        "passed": bool(passed),
        "performance_authorized": performance_authorized,
        "yardstick_perturbed": yardstick_perturbed,
        "perturbed_seeds": seeds,
        "uncalibrated_smoke": uncalibrated_smoke,
        "natural_routing": natural_routing,
        "routing_mode": routing_mode,
        "artifact_digest": artifact_digest,
        "ledger_digest": ledger_digest,
        "max_kl": max_kl,
        "yardstick_ratio": yardstick_ratio,
        "warning": warning,
    }


def _emit_verdict(kl_path: Path, summary: dict, verdict: dict) -> None:
    summary["numerical_verdict"] = verdict
    kl_path.write_text(json.dumps(summary, indent=2) + "\n")


def answer(arguments, results: dict[str, JobResult]) -> Answer:
    if (failure := _failed(results)) is not None:
        return failure
    if arguments.references_only:
        obtained = json.loads((results["references"].directory / "references.json").read_text())
        subject = held.name(arguments)
        return Answer((f"{subject} · {arguments.template.name} · references only",
                       *(f"{name}: {'cached' if each['cached'] else 'built this run'}"
                         for name, each in (("reference", obtained["reference"]),
                                            *((f"draw {seed}", draw) for seed, draw in
                                              zip(arguments.yardstick_perturbed or (), obtained["draws"]))))), True)
    if arguments.repeat:
        lines = tuple(results["repeats"].output())
        records = [json.loads(line) for line in lines if line.strip()]
        ok = bool(records) and all(record.get("differing", 1) == 0 for record in records)
        return Answer(lines, ok)
    if arguments.weight_cap:
        return _streamed(arguments, results)
    if arguments.selection is not None:
        return _selection(arguments, results)
    kl_path = results["kl"].directory / "kl.json"
    summary = json.loads(kl_path.read_text())
    qualification = getattr(arguments, "numerical_qualification", False)
    if (summary.get("objective") == "numerical_qualification") != qualification:
        _emit_verdict(kl_path, summary, build_numerical_verdict(arguments, summary, results, passed=False))
        return Answer(("KL objective differs from the requested execution",), False)
    reference = "cached" if summary["reference"]["cached"] else "built this run"
    lines = [
        f"{held.name(arguments)} · {arguments.template.name} · "
        f"reference {reference}",
        _line("vs reference", summary["build"]),
    ]
    if qualification:
        path = results["logits"].directory / "logits.json"
        if not path.is_file() or summary.get("receipt_sha256") != sha256(path):
            _emit_verdict(kl_path, summary, build_numerical_verdict(arguments, summary, results, passed=False))
            return Answer(("missing or mismatched numerical execution receipt",), False)
        header = json.loads(path.read_text())
        if header.get("objective") != summary["objective"] or "scoring" in header:
            _emit_verdict(kl_path, summary, build_numerical_verdict(arguments, summary, results, passed=False))
            return Answer(("incompatible numerical execution receipt",), False)
        lines.insert(0, f"Numerical qualification only · {header['qualification']['device']} · "
                        f"receipt {summary['receipt_sha256']} · no performance claim")
    if arguments.yardstick_perturbed is None:
        if getattr(arguments, "report_only", False):
            verdict = build_numerical_verdict(arguments, summary, results, passed=True)
            _emit_verdict(kl_path, summary, verdict)
            lines.append(SMOKE_WARNING)
            return Answer(tuple(lines), True)
        build = summary["build"]
        reasons = []
        positions = build.get("positions", 0)
        mean_kl = build.get("mean_kl")
        top1 = build.get("top1_agreement")
        if positions <= 0:
            reasons.append(f"positions={positions}")
        if mean_kl is None or not math.isfinite(mean_kl) or mean_kl >= CATASTROPHIC_MEAN_KL:
            reasons.append(f"mean_kl={mean_kl}")
        if top1 is None or not math.isfinite(top1) or top1 <= 0.0:
            reasons.append(f"top1_agreement={top1}")
        if reasons:
            verdict = build_numerical_verdict(arguments, summary, results, passed=False)
            _emit_verdict(kl_path, summary, verdict)
            lines.append(
                f"catastrophic divergence ({', '.join(reasons)})" + ("" if qualification else
                ": pass --report-only to ignore, or --yardstick-perturbed to judge against the storage-resolution bar")
            )
            lines.append(SMOKE_WARNING)
            return Answer(tuple(lines), False)
        verdict = build_numerical_verdict(arguments, summary, results, passed=True)
        _emit_verdict(kl_path, summary, verdict)
        lines.append(SMOKE_WARNING)
        return Answer(tuple(lines), True)
    resolution = summary.get("resolution")
    passed = isinstance(resolution, dict) and resolution.get("within") is True
    verdict = build_numerical_verdict(arguments, summary, results, passed=passed)
    _emit_verdict(kl_path, summary, verdict)
    if not isinstance(resolution, dict):
        return Answer((*lines, "missing storage-resolution yardstick judgement"), False)
    return Answer((*lines, *_resolution(resolution, arguments.yardstick_perturbed)), passed)


def _resolution(resolution: dict, seeds: list[int]) -> list[str]:
    """The references' storage-resolution judgement as they give it: the rows it could judge, the
    ratios of KL to each row's bar, the rows past it, and whether the build is within."""
    rows, ratio, over = resolution["rows"], resolution["ratio"], resolution["over"]
    if isinstance(resolution.get("fidelity_margin"), dict):
        margin = resolution["fidelity_margin"]
        policy = (
            f"margin {margin.get('observable', 'next_token_kl')} "
            f"(scale {margin.get('kl_bar_scale', 1.0):g}, local {margin.get('local_margin_bits', 1.85):g}b)"
        )
    else:
        policy = f"alpha {resolution.get('alpha', '—')}"
    lines = [f"{policy} · vocabulary {resolution['vocabulary']} · rows judgeable "
             f"{rows['judgeable']}, unjudgeable {rows['unjudgeable']}"]
    if ratio is not None:
        lines.append("ratio KL / bar: " + ", ".join(f"{name} {value:.4g}" for name, value in ratio.items()))
    if resolution["unjudgeable_top1_agreement"] is not None:
        lines.append(f"unjudgeable rows' top-1 agreement {100 * resolution['unjudgeable_top1_agreement']:.2f}%")
    lines.append(f"{len(over)} rows past the bar")
    lines += [f"  {_at(row)} ratio {row['ratio']:.4g}"
              f"{', top-1 flipped' if row['top1_flipped'] else ''}" for row in sorted(over, key=lambda row: -row["ratio"])[:10]]
    lines.append(("within" if resolution["within"] else "NOT within") + f" the storage-resolution bar (seeds {' '.join(map(str, seeds))})")
    return lines


def pair_jobs(arguments, base: str, candidate: str) -> tuple[tuple[str, str, Step], ...]:
    """(side, run name, step): each build renders the template and measures it, then the candidate
    is judged against the base, which refuses builds that rendered other tokens. Both run the
    base's tuning, or both the selection."""
    _subject(arguments)
    if arguments.numerical_qualification:
        raise SystemExit("ab kl: --numerical-qualification judges only one execution against its reference")
    if arguments.weight_cap:
        raise SystemExit("ab kl: --weight-cap compares loads of one build; run kl with it on each")
    if arguments.checkpoint is not None:
        raise SystemExit("ab kl: --checkpoint is a set the host holds, judged against the reference: run kl on each build")
    if arguments.selection is None:
        base_pinning, candidate_pinning = harness.RECORD, harness.REPLAY
    else:
        base_pinning = candidate_pinning = _selecting(arguments)
    return (
        (base, "base-logits", logits(arguments, pinning=base_pinning)),
        (candidate, "candidate-logits", logits(arguments, pinning=candidate_pinning)),
        (candidate, "kl", judge(arguments, "candidate-logits", base="base-logits")),
    )


def pair_answer(arguments, results: dict[str, JobResult]) -> Answer:
    if (failure := _failed(results)) is not None:
        return failure
    kl_path = results["kl"].directory / "kl.json"
    summary = json.loads(kl_path.read_text())
    lines = [
        f"{arguments.model} · {arguments.template.name}",
        _line("base vs reference", summary["base"]),
        _line("candidate vs reference", summary["build"]),
        "builds identical: " + ("yes (bit-identical outputs)" if summary["builds_identical"] else
                                f"no (mean KL between builds {summary['between_builds']['mean_kl']:.6f})"),
    ]
    changes, regressed = _changes(summary)
    lines += changes
    yardstick_requested = bool(getattr(arguments, "yardstick_perturbed", None))
    resolution = summary.get("resolution") if yardstick_requested else None
    within = (
        isinstance(resolution, dict) and resolution.get("within") is True
        if yardstick_requested
        else True
    )
    passed = (not regressed) and within
    verdict = build_numerical_verdict(arguments, summary, results, passed=passed)
    _emit_verdict(kl_path, summary, verdict)
    if yardstick_requested:
        if isinstance(resolution, dict):
            lines += _resolution(resolution, arguments.yardstick_perturbed)
        else:
            lines.append("missing storage-resolution yardstick judgement")
    else:
        lines.append(SMOKE_WARNING)
    return Answer(tuple(lines), passed)


INSTRUMENT = Instrument(
    name="kl",
    kind="fidelity",
    question="How far is one build from the float32 reference, on one template?",
    observable="divergence from the reference",
    selectors=("backend", "host", "build", "model-or-checkpoint", "template", "purpose", "estimate"),
    configure=configure,
    plan=plan,
    answer=answer,
    pairing=Pairing(pair_jobs, pair_answer),
)
